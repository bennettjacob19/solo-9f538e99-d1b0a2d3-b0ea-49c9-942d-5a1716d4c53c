"""Tests for shard failure reporting, transactional rollback and safe restart.

Scenarios added with the failure-recovery fix:
* a missing shard on a later round reports file+reason and rolls the model back
  to the last successful checkpoint; the file can be restored and a new round
  runs without restart, honouring marks made at its open;
* a failure on the very first round restores the initial zero model;
* malformed CSV / missing columns produce structured per-file errors;
* the error is published while the other reader is still blocked;
* partial updates committed before the failure are all voided;
* a start during the draining window gets the explicit "正在收尾" conflict;
* pure ``compute_batch`` never mutates the classifier and a late old-round
  compute cannot add a step to the new round;
* HTTP-level failure -> state -> recovery through the FastAPI app.
"""

from __future__ import annotations

import asyncio
import contextlib
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.classifier import LogisticClassifier
from app.main import app
from app.sample_store import ShardReadError, read_shard
from app.training import RoundStats, TrainingManager

REPO_DATA = Path(__file__).resolve().parent.parent / "data"


async def _wait_task(mgr: TrainingManager, timeout: float = 30.0) -> None:
    task = mgr._task
    assert task is not None
    await asyncio.wait_for(task, timeout=timeout)
    assert task.exception() is None


def _wait_http_settle(client: TestClient, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.get("/api/state").json()
        if not state["running"]:
            return state
        time.sleep(0.02)
    raise AssertionError("round did not settle in time")


@pytest.fixture()
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "data"
    d.mkdir()
    shutil.copy(REPO_DATA / "samples_part1.csv", d / "samples_part1.csv")
    shutil.copy(REPO_DATA / "samples_part2.csv", d / "samples_part2.csv")
    # Both sample_store.list_sample_ids and shard_paths resolve through this
    # module global; the imported names in app.training share the function.
    monkeypatch.setattr("app.sample_store.DATA_DIR", str(d))
    return d


# ---------------------------------------------------------------------------
# Core manager scenarios
# ---------------------------------------------------------------------------


async def test_missing_shard_second_round_rolls_back_and_restarts(data_dir: Path) -> None:
    mgr = TrainingManager()
    mgr.update_config(batch_size=8, read_delay=0, train_delay=0)

    await mgr.start_round()
    await _wait_task(mgr)
    good = mgr.get_state()
    assert good["round"]["status"] == "finished"
    cp_w = np.array(good["classifier"]["weights"], copy=True)
    cp_b = good["classifier"]["bias"]
    cp_steps = good["classifier"]["update_steps"]
    assert cp_steps == 6

    # A mark made before the failed restart is part of the roster snapshot of
    # whichever round opens next.
    mgr.mark_samples([5])

    # Move one shard away after the healthy round.
    hidden = data_dir / "samples_part1.hidden.csv"
    (data_dir / "samples_part1.csv").rename(hidden)

    await mgr.start_round()
    await _wait_task(mgr)
    failed = mgr.get_state()
    r2 = failed["round"]
    assert r2["status"] == "failed"
    assert failed["running"] is False
    assert r2["draining"] is False
    assert r2["rolled_back"] is True
    assert len(r2["shard_errors"]) == 1
    err = r2["shard_errors"][0]
    assert err["file"] == "samples_part1.csv"
    assert err["kind"] == "open"
    assert "samples_part1.csv" in r2["message"]
    assert "回滚" in r2["message"]

    # Model state is exactly the last successful round's end state.
    assert failed["classifier"]["update_steps"] == cp_steps == 6
    assert np.allclose(failed["classifier"]["weights"], cp_w)
    assert failed["classifier"]["bias"] == cp_b

    # Restore the file and open a fresh round: no restart needed.  The mark
    # (id 5) is honoured per the reopen-time roster.
    hidden.rename(data_dir / "samples_part1.csv")
    await mgr.start_round()
    await _wait_task(mgr)
    recovered = mgr.get_state()
    r3 = recovered["round"]
    assert r3["status"] == "finished"
    assert r3["file_reads"] == 2
    assert 5 not in r3["trained_ids"]
    assert len(r3["trained_ids"]) == 47
    # 47 samples, batch 8 -> six updates; cumulative grows from the restored 6.
    assert r3["update_steps"] == 6
    assert recovered["classifier"]["update_steps"] == cp_steps + 6


async def test_first_round_failure_restores_initial_model(data_dir: Path) -> None:
    mgr = TrainingManager()
    mgr.update_config(batch_size=8, read_delay=0, train_delay=0)
    # Manager construction listed ids from the intact dir; break a shard now.
    (data_dir / "samples_part2.csv").unlink()

    await mgr.start_round()
    await _wait_task(mgr)
    state = mgr.get_state()
    r = state["round"]
    assert r["status"] == "failed"
    assert r["shard_errors"][0]["file"] == "samples_part2.csv"
    assert r["rolled_back"] is True
    # First-round failure -> initial values, zero cumulative steps.
    assert state["classifier"]["update_steps"] == 0
    assert state["classifier"]["bias"] == 0.0
    assert all(w == 0.0 for w in state["classifier"]["weights"])


@pytest.mark.parametrize(
    "mutate,expected_reason_fragment",
    [
        (lambda p: p.write_text(
            "id,f1,f2,f3,f4,label\n"
            "0,0.1,0.2,0.3,0.4,1\n"
            "2,0.59,NOT_A_NUMBER,2.70,-3.21,0\n", encoding="utf-8"),
         "NOT_A_NUMBER"),
        (lambda p: p.write_text(
            "id,f1,f2,f3,label\n0,0.1,0.2,0.3,1\n", encoding="utf-8"),
         "缺少必需列"),
        (lambda p: p.write_text(
            "id,f1,f2,f3,f4,label\n0,0.1,0.2,0.3,0.4,7\n", encoding="utf-8"),
         "label 必须是 0 或 1"),
    ],
)
async def test_parse_errors_name_file_and_reason(
    data_dir: Path, mutate, expected_reason_fragment: str
) -> None:
    mgr = TrainingManager()
    mgr.update_config(batch_size=8, read_delay=0, train_delay=0)
    mutate(data_dir / "samples_part1.csv")

    await mgr.start_round()
    await _wait_task(mgr)
    state = mgr.get_state()
    r = state["round"]
    assert r["status"] == "failed"
    assert len(r["shard_errors"]) == 1
    err = r["shard_errors"][0]
    assert err["file"] == "samples_part1.csv"
    assert expected_reason_fragment in err["reason"]
    assert err["kind"] == "parse"
    assert "samples_part1.csv" in r["message"]
    # First round failed -> initial model restored.
    assert state["classifier"]["update_steps"] == 0
    assert all(w == 0.0 for w in state["classifier"]["weights"])


async def test_error_published_even_when_other_reader_still_reading(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.training as training_mod

    real_read = training_mod.read_shard
    slow_started = threading.Event()   # the healthy shard's worker is blocked
    slow_release = threading.Event()
    slow_finished = threading.Event()

    def patched_read(path: str, read_delay: float):
        if path.endswith("samples_part1.csv"):
            # The bad shard only reports once the other reader is demonstrably
            # still in flight (its worker is parked on slow_release).
            slow_started.wait(10)
            raise ShardReadError(path, "模拟：分片被移走", kind="open")
        # The good shard's read stays in flight until the test releases it.
        slow_started.set()
        slow_release.wait(10)
        try:
            return real_read(path, 0.0)
        finally:
            slow_finished.set()

    monkeypatch.setattr(training_mod, "read_shard", patched_read)

    mgr = TrainingManager()
    mgr.update_config(batch_size=8, read_delay=0, train_delay=0)
    await mgr.start_round()

    # The failing shard's error must reach state while the slow reader has not
    # returned yet (the bad reader itself waited for that condition).
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        r = mgr.get_state()["round"]
        if r["shard_errors"]:
            break
        await asyncio.sleep(0.01)
    r = mgr.get_state()["round"]
    assert len(r["shard_errors"]) == 1
    assert r["shard_errors"][0]["file"] == "samples_part1.csv"
    assert r["shard_errors"][0]["reason"] == "模拟：分片被移走"
    assert slow_started.is_set()
    assert not slow_finished.is_set()  # other reader still in flight

    await _wait_task(mgr)
    state = mgr.get_state()
    assert state["round"]["status"] == "failed"
    assert state["running"] is False
    # Release the lingering worker thread for a clean process exit.
    slow_release.set()
    assert slow_finished.wait(5)


async def test_partial_updates_before_failure_are_all_rolled_back(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.training as training_mod

    real_read = training_mod.read_shard
    engage = {"on": False}
    bad_entered = threading.Event()
    bad_release = threading.Event()

    def patched_read(path: str, read_delay: float):
        if engage["on"] and path.endswith("samples_part1.csv"):
            bad_entered.set()
            bad_release.wait(10)
            raise ShardReadError(path, "模拟：坏分片在另一路训练后才报错", kind="parse")
        return real_read(path, 0.0)

    monkeypatch.setattr(training_mod, "read_shard", patched_read)

    mgr = TrainingManager()
    mgr.update_config(batch_size=8, read_delay=0, train_delay=0)
    await mgr.start_round()
    await _wait_task(mgr)
    good = mgr.get_state()
    assert good["round"]["status"] == "finished"
    cp_w = np.array(good["classifier"]["weights"], copy=True)
    cp_b = good["classifier"]["bias"]
    cp_steps = good["classifier"]["update_steps"]
    assert cp_steps == 6

    # Round 2: arm the fault only now.  Part1's read is parked; part2
    # (ids 24-47, 24 rows) drives three batches and commits real updates
    # before the bad shard surfaces.
    engage["on"] = True
    await mgr.start_round()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if mgr.get_state()["classifier"]["update_steps"] >= cp_steps + 3:
            break
        await asyncio.sleep(0.01)
    mid = mgr.get_state()
    assert mid["classifier"]["update_steps"] == cp_steps + 3
    assert not np.allclose(mid["classifier"]["weights"], cp_w)  # updates landed
    assert bad_entered.wait(5)

    # Now let the failing reader report; the round must abort and roll back.
    bad_release.set()
    await _wait_task(mgr)

    failed = mgr.get_state()
    r = failed["round"]
    assert r["status"] == "failed"
    assert r["shard_errors"][0]["file"] == "samples_part1.csv"
    assert r["update_steps"] == 3  # three voided batch steps in the round record
    assert failed["classifier"]["update_steps"] == cp_steps
    assert np.allclose(failed["classifier"]["weights"], cp_w)
    assert failed["classifier"]["bias"] == cp_b
    assert r["rolled_back"] is True


async def test_start_during_draining_reports_winding_down() -> None:
    mgr = TrainingManager()

    async def _old_work() -> None:
        await asyncio.sleep(10)

    old_task = asyncio.create_task(_old_work())
    mgr._task = old_task
    mgr._stats = RoundStats(
        round_no=1, status="failed", draining=True,
        message="分片出错，正在收尾……",
    )
    try:
        with pytest.raises(RuntimeError, match="正在收尾"):
            await mgr.start_round()
    finally:
        old_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await old_task


async def test_pure_compute_does_not_mutate_and_commit_counts_step() -> None:
    clf = LogisticClassifier(n_features=4)
    x = np.array([[0.1, -0.2, 0.3, -0.4], [0.5, 0.1, -0.3, 0.2]])
    y = np.array([1, 0])
    w_before = clf.weights.copy()
    b_before = clf.bias
    steps_before = clf.update_steps

    new_w, new_b, result = clf.compute_batch(x, y)
    assert not np.allclose(new_w, w_before)  # proposed update differs
    assert result.batch_size == 2
    # The pure call changed nothing on the classifier.
    assert np.allclose(clf.weights, w_before)
    assert clf.bias == b_before
    assert clf.update_steps == steps_before

    clf.apply_update(new_w, new_b)
    assert clf.update_steps == steps_before + 1
    assert np.allclose(clf.weights, new_w)
    assert clf.bias == new_b


async def test_late_old_round_compute_never_commits_into_new_round(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.training as training_mod

    real_read = training_mod.read_shard
    patch_active = {"on": True}
    bad_armed = threading.Event()      # release the parked bad-shard read
    bad_entered = threading.Event()
    compute_gate = threading.Event()   # hold the old round's first compute
    compute_started = threading.Event()
    compute_released = threading.Event()
    orig_compute = LogisticClassifier.compute_batch
    first_call = {"done": False}

    def slow_compute(self: LogisticClassifier, x, y):
        if not first_call["done"]:
            first_call["done"] = True
            compute_started.set()
            compute_gate.wait(10)  # old round's compute is in flight at abort
            compute_released.set()
        return orig_compute(self, x, y)

    monkeypatch.setattr(LogisticClassifier, "compute_batch", slow_compute)

    def patched_read(path: str, read_delay: float):
        if patch_active["on"] and path.endswith("samples_part1.csv"):
            bad_entered.set()
            bad_armed.wait(10)  # keep the failing shard pending until ordered
            raise ShardReadError(path, "模拟：分片被移走", kind="open")
        return real_read(path, 0.0)

    monkeypatch.setattr(training_mod, "read_shard", patched_read)

    mgr = TrainingManager()
    mgr.update_config(batch_size=1, read_delay=0, train_delay=0)
    await mgr.start_round()

    # The healthy shard's first sample reaches the trainer and its compute is
    # blocked in a worker thread; the bad shard is still parked.
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if compute_started.is_set() and bad_entered.is_set():
            break
        await asyncio.sleep(0.01)
    assert compute_started.is_set()
    assert bad_entered.is_set()
    assert mgr.get_state()["classifier"]["update_steps"] == 0

    # Arm the bad shard: the round fails and aborts while the compute thread is
    # still blocked.  Cleanup/rollback must finish without its result.
    bad_armed.set()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if mgr.get_state()["round"]["shard_errors"]:
            break
        await asyncio.sleep(0.01)
    assert mgr.get_state()["round"]["status"] == "failed"
    await _wait_task(mgr)
    assert mgr.get_state()["classifier"]["update_steps"] == 0

    # Let the abandoned old compute finish; its result must be discarded.
    compute_gate.set()
    assert compute_released.wait(5)
    await asyncio.sleep(0.2)

    # New round with both shards healthy and the standard batch size.
    patch_active["on"] = False
    mgr.update_config(batch_size=8, read_delay=0, train_delay=0)
    await mgr.start_round()
    await _wait_task(mgr)

    state = mgr.get_state()
    assert state["round"]["status"] == "finished"
    assert state["round"]["update_steps"] == 6
    # Exactly the new round's six steps — the stale compute added nothing.
    assert state["classifier"]["update_steps"] == 6
    assert np.all(np.isfinite(state["classifier"]["weights"]))


# ---------------------------------------------------------------------------
# Direct store-level checks
# ---------------------------------------------------------------------------


def test_read_shard_missing_raises_structured_error(tmp_path: Path) -> None:
    missing = tmp_path / "nope.csv"
    with pytest.raises(ShardReadError) as excinfo:
        read_shard(str(missing), 0)
    err = excinfo.value
    assert err.file == "nope.csv"
    assert err.kind == "open"
    assert "打不开" in err.reason


def test_read_shard_good_file_parses(tmp_path: Path) -> None:
    src = REPO_DATA / "samples_part1.csv"
    dst = tmp_path / "samples_part1.csv"
    shutil.copy(src, dst)
    samples = read_shard(str(dst), 0)
    assert len(samples) == 24
    assert samples[0].sample_id == 0
    assert len(samples[0].features) == 4
    assert samples[0].label in (0, 1)


# ---------------------------------------------------------------------------
# HTTP-level flow through the real FastAPI app (page polling uses /api/state)
# ---------------------------------------------------------------------------


def test_http_failure_recovery_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = tmp_path / "data"
    d.mkdir()
    shutil.copy(REPO_DATA / "samples_part1.csv", d / "samples_part1.csv")
    shutil.copy(REPO_DATA / "samples_part2.csv", d / "samples_part2.csv")
    monkeypatch.setattr("app.sample_store.DATA_DIR", str(d))

    with TestClient(app) as client:
        client.post("/api/reset")
        client.put("/api/config", json={
            "batch_size": 8, "read_delay": 0, "train_delay": 0})

        res = client.post("/api/train/start")
        assert res.status_code == 200
        state = _wait_http_settle(client)
        assert state["round"]["status"] == "finished"
        assert state["classifier"]["update_steps"] == 6

        # Remove a shard and start another round from the page-equivalent API.
        (d / "samples_part1.csv").rename(d / "samples_part1.gone")
        res = client.post("/api/train/start")
        assert res.status_code == 200

        deadline = time.monotonic() + 10
        failed = None
        while time.monotonic() < deadline:
            st = client.get("/api/state").json()
            if st["round"]["shard_errors"]:
                failed = st
                break
            time.sleep(0.02)
        assert failed is not None, "page state never exposed the shard error"
        assert failed["round"]["shard_errors"][0]["file"] == "samples_part1.csv"
        assert "reason" in failed["round"]["shard_errors"][0]

        settled = _wait_http_settle(client)
        assert settled["round"]["status"] == "failed"
        assert settled["running"] is False
        assert settled["classifier"]["update_steps"] == 6  # rolled back

        # Restore and restart without any server restart.
        (d / "samples_part1.gone").rename(d / "samples_part1.csv")
        res = client.post("/api/train/start")
        assert res.status_code == 200
        recovered = _wait_http_settle(client)
        assert recovered["round"]["status"] == "finished"
        assert recovered["round"]["file_reads"] == 2
        assert recovered["classifier"]["update_steps"] == 12

        client.post("/api/reset")


def test_http_concurrent_start_returns_conflict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = tmp_path / "data"
    d.mkdir()
    shutil.copy(REPO_DATA / "samples_part1.csv", d / "samples_part1.csv")
    shutil.copy(REPO_DATA / "samples_part2.csv", d / "samples_part2.csv")
    monkeypatch.setattr("app.sample_store.DATA_DIR", str(d))

    with TestClient(app) as client:
        client.post("/api/reset")
        client.put("/api/config", json={
            "batch_size": 8, "read_delay": 0.5, "train_delay": 0})
        assert client.post("/api/train/start").status_code == 200
        time.sleep(0.15)
        conflict = client.post("/api/train/start")
        assert conflict.status_code == 409
        assert "already running" in conflict.json()["detail"]
        _wait_http_settle(client)
        client.post("/api/reset")

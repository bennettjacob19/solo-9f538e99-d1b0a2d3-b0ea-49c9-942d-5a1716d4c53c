"""Round-based training orchestration with failure recovery.

Concurrency model
-----------------
* At round start a **roster snapshot** is taken: the sample ids that are NOT
  marked at that moment.  Marks added while a round is running have no effect
  on the running round ("本轮用开轮时的名单跑完") but apply to the next round
  when it opens.
* Two readers read the two shard files in parallel (``asyncio.to_thread``)
  and push rows into one bounded merge queue.  The queue holds at most one
  batch worth of samples (``maxsize=batch_size``), so the two readers together
  can never prefetch more than one batch ("两路合计最多预读一批").
* The trainer pulls batches from the queue and applies one NumPy classifier
  update per batch.  A short final batch still triggers an update
  ("尾批不足也更新模型").  Every roster sample is trained exactly once.
* The sample files are re-read from disk on every round; each shard read is
  counted in ``file_reads``.

Failure semantics (the recovery contract)
-----------------------------------------
* A shard that cannot be opened or parsed is reported immediately with the
  **file name and reason** (``RoundStats.shard_errors``), without waiting for
  the other reader.  The round is then aborted: reader/trainer tasks are
  cancelled and awaited ("正在收尾" while ``RoundStats.draining`` is true).
* Every update the failed round committed is voided: the classifier is
  restored to the checkpoint taken at round open, which is exactly the state
  after the last successfully finished round (or the initial weights/bias/
  step counter for the very first round).
* The round task only finishes after cancellation/cleanup and rollback, so a
  new round can be started immediately afterwards without restarting the
  service.  A start attempted during the short draining window gets a explicit
  "正在收尾" conflict message.
* Each round has a monotonic **generation** (``epoch``).  Worker threads only
  run pure ``compute_batch`` math; committing a result happens on the event
  loop after an epoch/status check.  Late reads or computations from an old
  round can therefore never mutate the new round.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from dataclasses import dataclass, field

from .classifier import ClassifierCheckpoint, LogisticClassifier
from .sample_store import (
    Sample,
    ShardReadError,
    list_sample_ids,
    read_shard,
    shard_paths,
)

# Sentinels pushed by each reader when their shard is exhausted.
_SHARD_DONE = object()


@dataclass
class RoundConfig:
    batch_size: int = 8
    read_delay: float = 0.2
    train_delay: float = 0.2


@dataclass
class RoundStats:
    round_no: int
    # idle | reading | training | finished | empty | failed
    status: str = "idle"
    roster: list[int] = field(default_factory=list)
    trained_ids: list[int] = field(default_factory=list)
    update_steps: int = 0
    file_reads: int = 0
    first_batch_wait_ms: float | None = None
    last_loss: float | None = None
    last_accuracy: float | None = None
    started_at: float | None = None
    finished_at: float | None = None
    message: str = ""
    # Structured per-shard failures: [{"file", "path", "reason", "kind"}].
    shard_errors: list[dict] = field(default_factory=list)
    # True while a failed round is cancelling/awaiting old tasks and rolling
    # the model back; the UI shows "正在收尾" during this window.
    draining: bool = False
    # True once the failed round's updates have been rolled back.
    rolled_back: bool = False


class TrainingManager:
    def __init__(self) -> None:
        self._all_ids: list[int] = list_sample_ids()
        self._marked: set[int] = set()
        self._config = RoundConfig()
        self._classifier = LogisticClassifier()
        self._stats = RoundStats(round_no=0)
        self._task: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        # Bookkeeping used to verify the exactly-once guarantee.
        self._roster_seen: set[int] = set()
        # Monotonic round generation: stale round results are discarded.
        self._epoch = 0
        # Classifier state at the open of the current/last round.  For a
        # failed round this is the last confirmed-good checkpoint.
        self._checkpoint: ClassifierCheckpoint | None = None

    # ------------------------------------------------------------------ state
    def get_state(self) -> dict:
        return {
            "all_sample_ids": self._all_ids,
            "marked_ids": sorted(self._marked),
            "config": {
                "batch_size": self._config.batch_size,
                "read_delay": self._config.read_delay,
                "train_delay": self._config.train_delay,
            },
            "round": {
                "round_no": self._stats.round_no,
                "status": self._stats.status,
                "roster": self._stats.roster,
                "trained_ids": self._stats.trained_ids,
                "update_steps": self._stats.update_steps,
                "cumulative_update_steps": self._classifier.update_steps,
                "file_reads": self._stats.file_reads,
                "first_batch_wait_ms": self._stats.first_batch_wait_ms,
                "last_loss": self._stats.last_loss,
                "last_accuracy": self._stats.last_accuracy,
                "message": self._stats.message,
                "shard_errors": list(self._stats.shard_errors),
                "draining": self._stats.draining,
                "rolled_back": self._stats.rolled_back,
            },
            "classifier": self._classifier.snapshot(),
            "running": self._task is not None and not self._task.done(),
        }

    # ------------------------------------------------------------- marking API
    def mark_samples(self, ids: list[int]) -> dict:
        unknown = sorted(set(ids) - set(self._all_ids))
        if unknown:
            raise KeyError(f"unknown sample ids: {unknown}")
        self._marked.update(ids)
        return {"marked_ids": sorted(self._marked)}

    def unmark_samples(self, ids: list[int]) -> dict:
        self._marked.difference_update(ids)
        return {"marked_ids": sorted(self._marked)}

    def update_config(self, batch_size: int | None, read_delay: float | None,
                      train_delay: float | None) -> dict:
        if self.running:
            raise RuntimeError("config changes take effect on the next round; "
                               "wait for the current round to finish")
        if batch_size is not None:
            if batch_size < 1:
                raise ValueError("batch_size must be >= 1")
            self._config.batch_size = int(batch_size)
        if read_delay is not None:
            if read_delay < 0:
                raise ValueError("read_delay must be >= 0")
            self._config.read_delay = float(read_delay)
        if train_delay is not None:
            if train_delay < 0:
                raise ValueError("train_delay must be >= 0")
            self._config.train_delay = float(train_delay)
        return self.get_state()["config"]

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def reset(self) -> None:
        """Reset all round/mark/model state (used by tests and for manual reset)."""
        if self.running:
            raise RuntimeError("cannot reset while a round is running")
        self._marked.clear()
        self._classifier = LogisticClassifier()
        self._stats = RoundStats(round_no=0)
        self._task = None
        self._roster_seen = set()
        self._epoch = 0
        self._checkpoint = None

    # ------------------------------------------------------------- round control
    async def start_round(self) -> RoundStats:
        async with self._lock:
            if self.running:
                if self._stats.status == "failed":
                    # The failed round's task is still in its cleanup window.
                    raise RuntimeError(
                        "上一轮分片出错后正在收尾（取消未完成的读取/计算并回滚），"
                        "请稍候片刻再启动新一轮。"
                    )
                raise RuntimeError("a training round is already running")
            # Snapshot the roster at round open: current marks only.
            roster = [sid for sid in self._all_ids if sid not in self._marked]
            round_no = self._stats.round_no + 1
            stats = RoundStats(round_no=round_no, roster=roster)
            self._stats = stats
            self._roster_seen = set()
            if not roster:
                stats.status = "empty"
                stats.message = "名单为空：没有可训练样本，已暂停。请先取消部分剔除标记。"
                return stats
            stats.status = "reading"
            stats.message = f"第 {round_no} 轮开始，名单 {len(roster)} 个样本。"
            # Checkpoint the last confirmed-good model.  At this point no
            # update of the new round has happened, so this is either the
            # end state of the last successful round or the initial model.
            self._checkpoint = self._classifier.checkpoint()
            self._epoch += 1
            epoch = self._epoch
            self._task = asyncio.create_task(self._run_round(epoch, roster))
            return stats

    # ------------------------------------------------------------- round body
    async def _run_round(self, epoch: int, roster: list[int]) -> None:
        stats = self._stats
        roster_set = set(roster)
        queue: asyncio.Queue = asyncio.Queue(
            maxsize=max(1, self._config.batch_size)
        )
        start_mono = time.monotonic()
        stats.started_at = time.time()
        # Set by a reader as soon as its shard fails, so the supervisor aborts
        # without waiting for the other reader.
        failure_event = asyncio.Event()

        reader_tasks = [
            asyncio.create_task(
                self._reader(epoch, path, queue, roster_set, failure_event)
            )
            for path in shard_paths()
        ]
        trainer_task = asyncio.create_task(
            self._trainer(epoch, queue, len(reader_tasks), start_mono)
        )
        all_tasks = [trainer_task, *reader_tasks]

        try:
            failure_waiter = asyncio.create_task(failure_event.wait())
            try:
                await asyncio.wait(
                    {trainer_task, failure_waiter},
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                failure_waiter.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await failure_waiter

            if failure_event.is_set():
                await self._abort_round(all_tasks)
                return

            trainer_exc = trainer_task.exception() if trainer_task.done() else None
            if trainer_exc is not None:
                await self._abort_round(
                    all_tasks,
                    reason=f"训练计算异常：{type(trainer_exc).__name__}: {trainer_exc}",
                )
                return

            # The trainer's loop exits only after every reader sent _SHARD_DONE;
            # join the readers defensively and surface any unexpected death.
            reader_results = await asyncio.gather(
                *reader_tasks, return_exceptions=True
            )
            for result in reader_results:
                if isinstance(result, BaseException):
                    await self._abort_round(
                        all_tasks,
                        reason=f"读取任务异常：{type(result).__name__}: {result}",
                    )
                    return
        except asyncio.CancelledError:
            # The round task itself is being torn down (e.g. server shutdown).
            await self._abort_round(all_tasks, reason="轮次被取消")
            raise
        except BaseException as exc:  # pragma: no cover - defensive boundary
            await self._abort_round(
                all_tasks,
                reason=f"轮次异常：{type(exc).__name__}: {exc}",
            )
            raise

        self._finalize_success(roster_set)

    def _record_shard_error(self, exc: ShardReadError) -> None:
        """Publish a structured shard failure for the page to render."""
        info = exc.to_dict()
        if info not in self._stats.shard_errors:
            self._stats.shard_errors.append(info)
        # Flip the visible state immediately; the supervisor performs the
        # actual cancellation/rollback a few loop steps later.
        self._stats.status = "failed"
        self._stats.draining = True
        self._stats.message = (
            f"第 {self._stats.round_no} 轮分片读取失败（{exc.file}：{exc.reason}），"
            "正在收尾并回滚本轮更新……"
        )

    async def _abort_round(
        self, tasks: list[asyncio.Task], reason: str | None = None
    ) -> None:
        """Cancel old work, wait for it, roll the model back, publish failure."""
        stats = self._stats
        stats.status = "failed"
        stats.draining = True
        stats.finished_at = time.time()

        # Stop every reader/trainer of this round.  Worker threads blocked in
        # file IO or pure NumPy math are not killed, but their awaiting tasks
        # are cancelled and their results are never committed (see the epoch/
        # status guards in ``_trainer`` and the pure ``compute_batch``).
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

        # Void all updates committed by the failed round: restore the
        # last-confirmed-good checkpoint (initial model on first-round failure).
        if self._checkpoint is not None:
            self._classifier.restore(self._checkpoint)
        stats.rolled_back = True
        stats.draining = False

        if stats.shard_errors:
            details = "\n".join(
                f"• {err['file']}：{err['reason']}" for err in stats.shard_errors
            )
            stats.message = (
                f"第 {stats.round_no} 轮失败：本轮已提交的 "
                f"{stats.update_steps} 步更新全部作废并已回滚，权重、偏置与累计步数"
                f"回到上一次成功跑完时的值（累计 {self._classifier.update_steps} 步）。\n"
                f"分片问题：\n{details}\n"
                "修好或放回文件后无需重启服务，直接重新启动新一轮即可；"
                "新名单按重开时的剔除标记确定。"
            )
        else:
            stats.message = (
                f"第 {stats.round_no} 轮失败（{reason or '训练过程异常'}）："
                f"本轮 {stats.update_steps} 步更新已全部作废并回滚到上一次"
                "成功状态；排除故障后可直接重开新一轮。"
            )

    def _finalize_success(self, roster_set: set[int]) -> None:
        stats = self._stats
        # Exactly-once assertion: roster size == unique trained ids.
        if self._roster_seen != roster_set:
            missing = sorted(roster_set - self._roster_seen)
            extra = sorted(self._roster_seen - roster_set)
            stats.message += f" [警告] 名单不一致 missing={missing} extra={extra}"
        stats.status = "finished"
        stats.draining = False
        stats.rolled_back = False
        stats.finished_at = time.time()
        stats.message = (
            f"第 {stats.round_no} 轮完成：训练 {len(stats.trained_ids)} 个样本，"
            f"更新 {stats.update_steps} 步，读文件 {stats.file_reads} 次。"
        )
        # Confirm the new last-good checkpoint.
        self._checkpoint = self._classifier.checkpoint()

    async def _reader(self, epoch: int, path: str, queue: asyncio.Queue,
                      roster_set: set[int], failure_event: asyncio.Event) -> None:
        """Read one shard file in a worker thread, enqueue roster rows only."""
        try:
            samples: list[Sample] = await asyncio.to_thread(
                read_shard, path, self._config.read_delay
            )
        except ShardReadError as exc:
            # Report immediately (file + reason); do not send _SHARD_DONE so
            # the trainer cannot finish while this shard is missing.
            self._record_shard_error(exc)
            failure_event.set()
            return
        except Exception as exc:  # defensive: never die silently and hang queue
            self._record_shard_error(
                ShardReadError(
                    path, f"读取失败（{type(exc).__name__}: {exc}）", kind="read"
                )
            )
            failure_event.set()
            return

        # Stale round (cannot normally happen because rounds are serialized,
        # but keep the generation boundary explicit).
        if epoch != self._epoch:
            return

        self._stats.file_reads += 1
        for sample in samples:
            if sample.sample_id not in roster_set:
                continue
            # Backpressure: the bounded queue caps total prefetched rows at
            # one batch across both readers.
            await queue.put(sample)
        await queue.put(_SHARD_DONE)

    async def _trainer(self, epoch: int, queue: asyncio.Queue,
                       n_readers: int, start_mono: float) -> None:
        import numpy as np

        done_readers = 0
        batch: list[Sample] = []
        first_batch_timed = False

        while done_readers < n_readers or not queue.empty() or batch:
            item = await queue.get()
            if item is _SHARD_DONE:
                done_readers += 1
                # NOTE: no `continue` here — the DONE must fall through to the
                # tail-batch check below so the final short batch (which may
                # be sitting in `batch` when the last DONE arrives) updates.
            else:
                batch.append(item)

            # Train when a full batch is ready, or when all readers are done
            # and the remaining (possibly short) batch is all we will get.
            should_train = (
                len(batch) >= self._config.batch_size
                or (done_readers == n_readers and queue.empty() and batch)
            )
            if not should_train:
                continue

            if not first_batch_timed:
                self._stats.first_batch_wait_ms = round(
                    (time.monotonic() - start_mono) * 1000.0, 2
                )
                first_batch_timed = True
            if self._stats.status != "failed" and epoch == self._epoch:
                self._stats.status = "training"

            x = np.array([s.features for s in batch], dtype=np.float64)
            y = np.array([s.label for s in batch], dtype=np.float64)
            # Pure math in the worker thread; no shared mutation there.
            new_weights, new_bias, result = await asyncio.to_thread(
                self._classifier.compute_batch, x, y
            )
            # Discard late results from a failed/stale round.
            if epoch != self._epoch or self._stats.status == "failed":
                return
            self._classifier.apply_update(new_weights, new_bias)

            if self._config.train_delay > 0:
                await asyncio.sleep(self._config.train_delay)
                if epoch != self._epoch or self._stats.status == "failed":
                    return

            for sample in batch:
                if sample.sample_id in self._roster_seen:
                    self._stats.message += (
                        f" [警告] 样本 {sample.sample_id} 被重复训练"
                    )
                self._roster_seen.add(sample.sample_id)
                self._stats.trained_ids.append(sample.sample_id)
            self._stats.update_steps += 1
            self._stats.last_loss = round(result.loss, 6)
            self._stats.last_accuracy = round(result.accuracy, 4)
            batch = []

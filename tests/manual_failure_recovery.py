"""Manual failure-recovery drill against a LIVE training server.

It performs the exact scenario from the task brief against the directory the
server reads (the Docker Compose setup bind-mounts ``./data`` to ``/app/data``,
so pass the host ``data/`` directory):

    python tests/manual_failure_recovery.py --data-dir ./data

Steps:
  1. reset + a healthy round (R1) and record the model checkpoint;
  2. move ``samples_part1.csv`` aside on the host and start R2: the page/API
     must report the file + reason immediately, the round fails and the model
     rolls back to the R1 checkpoint;
  3. put the file back, mark 3/11 through the API and start R3: recovery with
     the reopen-time roster (3/11 excluded);
  4. corrupt ``samples_part2.csv`` (bad numeric cell) and start R4: a parse
     error naming the file and CSV line; rollback to the R3 state;
  5. restore the shard and start R5: healthy again.

The script always restores the moved/corrupted files (try/finally).  It only
uses the HTTP API plus host filesystem moves; no browser required (the same
state is what the training page polls every 500 ms).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import httpx

BASE_DEFAULT = "http://127.0.0.1:8000"
MARK_IDS = [3, 11]


def wait_settle(c: httpx.Client, base: str, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        last = c.get(f"{base}/api/state").json()
        if not last["running"]:
            return last
        time.sleep(0.05)
    raise RuntimeError("round did not settle in time")


def start_and_watch(c: httpx.Client, base: str, label: str) -> dict:
    res = c.post(f"{base}/api/train/start")
    print(f"\n== {label}: POST /api/train/start -> {res.status_code}")
    if res.status_code != 200:
        print("   ", res.text)
        raise RuntimeError(f"{label}: start rejected")
    deadline = time.monotonic() + 30
    error_seen = None
    while time.monotonic() < deadline:
        state = c.get(f"{base}/api/state").json()
        rd = state["round"]
        if rd["shard_errors"] and error_seen is None:
            error_seen = rd["shard_errors"]
            print("    error published:",
                  json.dumps(rd["shard_errors"], ensure_ascii=False))
            print(f"    status={rd['status']} draining={rd['draining']} "
                  f"file_reads={rd['file_reads']}")
        if not state["running"]:
            return state
        time.sleep(0.02)
    raise RuntimeError(f"{label}: timed out")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=BASE_DEFAULT)
    parser.add_argument("--data-dir", required=True,
                        help="host directory containing samples_part1/2.csv "
                             "(the Compose bind mount source)")
    args = parser.parse_args()
    data = Path(args.data_dir).resolve()
    p1 = data / "samples_part1.csv"
    p2 = data / "samples_part2.csv"
    p1_moved = data / "samples_part1.manual-moved.csv"
    p2_bak = data / "samples_part2.manual-bak.csv"

    for path in (p1, p2):
        if not path.is_file():
            print(f"ERROR: shard not found: {path}")
            return 2

    # Self-heal a leftover move from an interrupted previous drill.
    if not p1.exists() and p1_moved.exists():
        os.rename(p1_moved, p1)
        print(f"Restored leftover {p1_moved.name} -> {p1.name}")
    if p2_bak.exists() and p2.read_text(encoding="utf-8").find("BADFEATURE") >= 0:
        shutil.move(str(p2_bak), p2)
        print(f"Restored leftover backup {p2_bak.name} -> {p2.name}")

    failures: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")
        if not cond:
            failures.append(name)

    p1_moved_exists = p1_moved.exists()
    try:
        with httpx.Client(timeout=10) as c:
            try:
                c.get(f"{args.base_url}/api/state", timeout=5)
            except httpx.HTTPError as exc:
                print(f"ERROR: cannot reach {args.base_url}: {exc}")
                print("Start the service first, e.g.: docker compose up --build")
                return 2

            c.post(f"{args.base_url}/api/reset")
            c.put(f"{args.base_url}/api/config", json={
                "batch_size": 8, "read_delay": 0.15, "train_delay": 0.1})

            s1 = start_and_watch(c, args.base_url, "R1 healthy baseline")
            r1 = s1["round"]
            check("R1 finished", r1["status"] == "finished", r1["status"])
            check("R1 trained 48", len(r1["trained_ids"]) == 48)
            cp_steps = s1["classifier"]["update_steps"]
            cp_w = list(s1["classifier"]["weights"])
            cp_b = s1["classifier"]["bias"]
            print(f"    checkpoint: cum_steps={cp_steps} "
                  f"bias={cp_b:.6f} w0={cp_w[0]:.4f}")

            # --- missing shard ------------------------------------------------
            print(f"\n-- move {p1.name} aside -> {p1_moved.name}")
            if p1_moved_exists:
                p1_moved.unlink()
            os.rename(p1, p1_moved)
            s2 = start_and_watch(c, args.base_url, "R2 missing shard")
            r2 = s2["round"]
            check("R2 failed", r2["status"] == "failed", r2["status"])
            check("R2 settled (running=false)", s2["running"] is False)
            check("R2 one shard error", len(r2["shard_errors"]) == 1)
            if r2["shard_errors"]:
                e = r2["shard_errors"][0]
                check("error file is samples_part1.csv",
                      e.get("file") == "samples_part1.csv", e.get("file", ""))
                check("error has reason", bool(e.get("reason")))
            check("R2 rolled back flag", r2["rolled_back"] is True)
            check("cum steps back to checkpoint",
                  s2["classifier"]["update_steps"] == cp_steps,
                  f"now={s2['classifier']['update_steps']}")
            check("weights restored",
                  all(abs(a - b) < 1e-12
                      for a, b in zip(s2["classifier"]["weights"], cp_w)))
            check("bias restored",
                  abs(s2["classifier"]["bias"] - cp_b) < 1e-12)
            print("    R2 message:\n      "
                  + r2["message"].replace("\n", "\n      "))

            # --- restore + marks + restart ----------------------------------
            print(f"\n-- restore {p1.name}; mark {MARK_IDS}")
            os.rename(p1_moved, p1)
            c.post(f"{args.base_url}/api/mark", json={"ids": MARK_IDS})
            s3 = start_and_watch(c, args.base_url, "R3 restart after repair")
            r3 = s3["round"]
            check("R3 finished", r3["status"] == "finished", r3["status"])
            check("R3 roster honours reopen marks (46, no 3/11)",
                  len(r3["trained_ids"]) == 46
                  and 3 not in r3["trained_ids"]
                  and 11 not in r3["trained_ids"],
                  f"n={len(r3['trained_ids'])}")
            check("R3 cum steps = checkpoint + 6",
                  s3["classifier"]["update_steps"] == cp_steps + 6,
                  str(s3["classifier"]["update_steps"]))
            cp_steps3 = s3["classifier"]["update_steps"]

            # --- parse error -------------------------------------------------
            print(f"\n-- corrupt {p2.name} with a bad numeric cell")
            shutil.copy2(p2, p2_bak)
            lines = p2.read_text(encoding="utf-8").splitlines()
            lines[2] = "25,0.100000,BADFEATURE,0.200000,-0.300000,1"
            p2.write_text("\n".join(lines) + "\n", encoding="utf-8")
            s4 = start_and_watch(c, args.base_url, "R4 parse error")
            r4 = s4["round"]
            check("R4 failed", r4["status"] == "failed", r4["status"])
            check("R4 error names samples_part2.csv",
                  bool(r4["shard_errors"])
                  and r4["shard_errors"][0]["file"] == "samples_part2.csv")
            if r4["shard_errors"]:
                reason = r4["shard_errors"][0].get("reason", "")
                print("    parse reason:", reason)
                check("reason cites the bad value/line",
                      "BADFEATURE" in reason or "行" in reason)
            check("R4 rolled back to R3 checkpoint",
                  s4["classifier"]["update_steps"] == cp_steps3,
                  str(s4["classifier"]["update_steps"]))

            # --- repair -------------------------------------------------------
            print(f"\n-- restore {p2.name}; final round")
            shutil.move(str(p2_bak), p2)
            s5 = start_and_watch(c, args.base_url, "R5 recovered")
            r5 = s5["round"]
            check("R5 finished", r5["status"] == "finished", r5["status"])
            check("R5 trained 46", len(r5["trained_ids"]) == 46)
            check("R5 cum steps = cp3 + 6",
                  s5["classifier"]["update_steps"] == cp_steps3 + 6,
                  str(s5["classifier"]["update_steps"]))
    finally:
        # Always put the shards back, even if the drill crashed mid-way.
        if p1_moved.exists() and not p1.exists():
            os.rename(p1_moved, p1)
        if p2_bak.exists():
            shutil.move(str(p2_bak), p2)
        print("\nFiles restored:", p1, p2)

    if failures:
        print(f"\nMANUAL DRILL FAILED: {len(failures)} check(s): {failures}")
        return 1
    print("\nMANUAL DRILL PASSED: missing-shard + parse-error recovery and "
          "rollback all verified against the live server.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

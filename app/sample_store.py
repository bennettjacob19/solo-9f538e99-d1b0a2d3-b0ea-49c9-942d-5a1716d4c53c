"""Sample-file access layer.

The two shard files are re-read from disk on every round (the requirement is
to re-read the sample files per round rather than reuse parsed rows).  Each
``read_shard`` call counts as one actual file read; the configurable read
delay is applied inside the call so tests can observe it.

Failures to open or parse a shard raise :class:`ShardReadError` carrying the
file name and a human-readable reason.  The training manager turns that into a
failed round with per-shard error reporting instead of letting a reader task
die silently and hanging the merge queue forever.
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass

DATA_DIR = os.environ.get(
    "SAMPLE_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data")
)
SHARD_FILES = ("samples_part1.csv", "samples_part2.csv")
REQUIRED_COLUMNS = ("id", "f1", "f2", "f3", "f4", "label")


class ShardReadError(Exception):
    """A shard could not be opened or parsed.

    ``path`` is the absolute shard path; ``reason`` is a Chinese,
    operator-facing explanation (the original error detail is appended).
    """

    def __init__(self, path: str, reason: str, kind: str = "read") -> None:
        self.path = path
        self.file = os.path.basename(path)
        self.reason = reason
        self.kind = kind
        super().__init__(f"{self.file}: {reason}")

    def to_dict(self) -> dict:
        return {"file": self.file, "path": self.path, "reason": self.reason,
                "kind": self.kind}


@dataclass(frozen=True)
class Sample:
    sample_id: int
    features: tuple[float, ...]
    label: int


def shard_paths() -> list[str]:
    return [os.path.normpath(os.path.join(DATA_DIR, name)) for name in SHARD_FILES]


def list_sample_ids() -> list[int]:
    """Read the files once at startup to know which ids exist."""
    ids: list[int] = []
    for path in shard_paths():
        ids.extend(sample.sample_id for sample in read_shard(path, 0.0))
    return sorted(ids)


def _parse_int(value: str, field: str, line_no: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ShardReadError(
            "", f"第 {line_no} 行字段 {field} 不是整数（值={value!r}）：{exc}",
            kind="parse",
        ) from exc


def _parse_float(value: str, field: str, line_no: int) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ShardReadError(
            "", f"第 {line_no} 行字段 {field} 不是数值（值={value!r}）：{exc}",
            kind="parse",
        ) from exc
    if not math.isfinite(result):
        raise ShardReadError(
            "", f"第 {line_no} 行字段 {field} 不是有限数值（值={value!r}）",
            kind="parse",
        )
    return result


def read_shard(path: str, read_delay: float) -> list[Sample]:
    """Parse one shard file. One call == one actual file read.

    Raises :class:`ShardReadError` (with file + reason) when the file cannot be
    opened, its header is wrong, or any row fails to parse.
    """
    try:
        fh = open(path, newline="", encoding="utf-8")
    except OSError as exc:
        raise ShardReadError(
            path,
            f"文件打不开或已被移走（{type(exc).__name__}: {exc}）",
            kind="open",
        ) from exc

    samples: list[Sample] = []
    with fh:
        try:
            reader = csv.DictReader(fh)
            header = reader.fieldnames
            if header is None:
                raise ShardReadError(path, "文件为空，缺少 CSV 表头", kind="parse")
            missing = [col for col in REQUIRED_COLUMNS if col not in header]
            if missing:
                raise ShardReadError(
                    path,
                    f"CSV 表头缺少必需列 {missing}；实际表头为 {header}",
                    kind="parse",
                )
            for row in reader:
                line_no = reader.line_num
                # DictReader maps short rows to None keys / missing values.
                if None in row:
                    raise ShardReadError(
                        path,
                        f"第 {line_no} 行列数多于表头（多余内容：{row[None]!r}）",
                        kind="parse",
                    )
                try:
                    sample_id = _parse_int(row["id"], "id", line_no)
                    features = tuple(
                        _parse_float(row[f"f{i}"], f"f{i}", line_no)
                        for i in range(1, 5)
                    )
                    label = _parse_int(row["label"], "label", line_no)
                except ShardReadError as exc:
                    # Re-anchor the error to this shard path.
                    raise ShardReadError(path, exc.reason, kind="parse") from exc
                if label not in (0, 1):
                    raise ShardReadError(
                        path,
                        f"第 {line_no} 行 label 必须是 0 或 1（实际 {label}）",
                        kind="parse",
                    )
                samples.append(
                    Sample(sample_id=sample_id, features=features, label=label)
                )
        except ShardReadError:
            raise
        except (csv.Error, OSError, UnicodeDecodeError) as exc:
            raise ShardReadError(
                path, f"CSV 解析失败（{type(exc).__name__}: {exc}）", kind="parse"
            ) from exc

    # The simulated file-read latency covers the whole read of this shard.
    # It is applied only after a successful parse so a broken shard reports
    # its error immediately, without waiting for the (possibly slow) other
    # reader.
    if read_delay > 0:
        import time

        time.sleep(read_delay)
    return samples

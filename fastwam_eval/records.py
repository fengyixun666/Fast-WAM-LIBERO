"""Validate the two public tables against the fixed LIBERO experiment design."""

import csv
import math
import re
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Callable, TypeVar

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PAIRED_SUITES = SUITES[2:]
TASKS_PER_SUITE = 10


@dataclass(frozen=True)
class Config:
    variant: str = "fastwam"
    steps: int = 10
    replan: int = 10
    shift: int = 5


# The 10-trial pilot supplies the default arm for all three sweeps.
CONFIGS = {
    "main": Config(),
    "pilot": Config(),
    **{f"steps_{n}": Config(steps=n) for n in (2, 5, 20)},
    **{f"replan_{k}": Config(replan=k) for k in (5, 16, 32)},
    "shift_1": Config(shift=1),
    "optional_first": Config("optional_first", shift=1),
    "optional_idm": Config("optional_idm", shift=1),
}


def suites_for(run: str) -> tuple[str, ...]:
    return SUITES if run in ("main", "pilot") else PAIRED_SUITES


TASK_KEYS = {
    (run, suite, task_id)
    for run in CONFIGS
    for suite in suites_for(run)
    for task_id in range(TASKS_PER_SUITE)
}
TIMING_KEYS = (
    ("fastwam", "eager", 10),
    *(("fastwam", "compiled", n) for n in (2, 5, 10, 20)),
    *((v, mode, 10) for v in ("optional_first", "optional_idm") for mode in ("eager", "compiled")),
)


@dataclass(frozen=True)
class Task:
    run: str
    suite: str
    task_id: int
    trials: int
    successes: int
    failed_trials: frozenset[int]
    task_seconds: float
    clip_psnr_db: float | None


@dataclass(frozen=True)
class Timing:
    variant: str
    execution: str
    steps: int
    text_ms: float
    vae_ms: float
    video_ms: float
    prefill_ms: float
    action_ms: float
    cached_ms: float
    full_ms: float
    no_kv_core_ms: float | None


def _integer(value: str, field: str) -> int:
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError(f"{field} must be a nonnegative integer")
    return int(value)


def _number(value: str, field: str, *, allow_zero: bool = False) -> float:
    try:
        x = float(value)
    except ValueError:
        raise ValueError(f"{field} must be numeric") from None
    if not math.isfinite(x) or x < 0 or (x == 0 and not allow_zero):
        requirement = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{field} must be finite and {requirement}")
    return x


def _task(r: dict[str, str]) -> Task:
    run = r["run"]
    n = _integer(r["trials"], "trials")
    if n != (50 if run == "main" else 10):
        raise ValueError(f"wrong trial count for {run}")
    wins = _integer(r["successes"], "successes")
    failed = [_integer(s, "failed_trials") for s in r["failed_trials"].split()]
    if any(i >= n for i in failed):
        raise ValueError("failed trial index out of range")
    if len(failed) != len(set(failed)):
        raise ValueError("duplicate failed trial index")
    if n != wins + len(failed):
        raise ValueError("successes and failures do not sum to trials")
    psnr = r["clip_psnr_db"]
    if bool(psnr) != (run == "optional_idm"):
        raise ValueError("clip_psnr_db is required only for optional_idm")
    return Task(
        run, r["suite"], _integer(r["task_id"], "task_id"), n, wins,
        frozenset(failed), _number(r["task_seconds"], "task_seconds"),
        _number(psnr, "clip_psnr_db", allow_zero=True) if psnr else None,
    )


def _timing(r: dict[str, str]) -> Timing:
    variant = r["variant"]
    key = (variant, r["execution"], _integer(r["steps"], "steps"))
    no_kv = r["no_kv_core_ms"]
    if bool(no_kv) != (key == ("fastwam", "eager", 10)):
        raise ValueError("no_kv_core_ms belongs only to fastwam eager 10")
    video = _number(r["video_ms"], "video_ms", allow_zero=True)
    if (video > 0) != (variant == "optional_idm"):
        raise ValueError("video_ms must be positive only for the explicit video path")
    return Timing(
        *key, _number(r["text_ms"], "text_ms"), _number(r["vae_ms"], "vae_ms"),
        video, _number(r["prefill_ms"], "prefill_ms"), _number(r["action_ms"], "action_ms"),
        _number(r["cached_ms"], "cached_ms"), _number(r["full_ms"], "full_ms"),
        _number(no_kv, "no_kv_core_ms") if no_kv else None,
    )


Record = TypeVar("Record", Task, Timing)
Key = tuple[str, str, int]


def _read_table(
    path: Path,
    record: type[Record],
    parse: Callable[[dict[str, str]], Record],
    expected: set[Key],
) -> dict[Key, Record]:
    columns = [f.name for f in fields(record)]
    data = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        try:
            if next(reader, None) != columns:
                raise ValueError("expected header " + ",".join(columns))
            for values in reader:
                if len(values) != len(columns):
                    raise ValueError(f"expected {len(columns)} fields, got {len(values)}")
                item = parse(dict(zip(columns, values)))
                # Both tables start with their compound primary key.
                key = tuple(getattr(item, column) for column in columns[:3])
                if key not in expected:
                    raise ValueError(f"unexpected key {key}")
                if key in data:
                    raise ValueError(f"duplicate key {key}")
                data[key] = item
        except (csv.Error, ValueError) as exc:
            raise ValueError(f"{path.name}:{reader.line_num}: {exc}") from exc
    missing = expected.difference(data)
    if missing:
        noun = "row" if len(missing) == 1 else "rows"
        raise ValueError(f"{path.name}: missing {len(missing)} {noun}, first key {min(missing)}")
    return data


def load_tables(directory: Path) -> tuple[dict[Key, Task], dict[Key, Timing]]:
    tasks = _read_table(directory / "tasks.csv", Task, _task, TASK_KEYS)
    timings = _read_table(directory / "timing.csv", Timing, _timing, set(TIMING_KEYS))
    return tasks, timings

"""Aggregate binary rollout outcomes and the separately measured inference timings."""

import math
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from .records import CONFIGS, PAIRED_SUITES, TIMING_KEYS, Task, Timing, load_tables, suites_for

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data"
TrialID = tuple[str, int, int]


def wilson95(wins: int, n: int) -> list[float]:
    """Approximate binomial interval, in percentage points."""
    if n <= 0 or not 0 <= wins <= n:
        raise ValueError("expected 0 <= wins <= n and n > 0")
    z = 1.959963984540054
    p = wins / n
    center = p + z * z / (2 * n)
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    scale = 1 + z * z / n
    return [max(0.0, 100 * (center - half) / scale), min(100.0, 100 * (center + half) / scale)]


def _summary(tasks: list[Task]) -> dict:
    n = sum(t.trials for t in tasks)
    wins = sum(t.successes for t in tasks)
    db = [t.clip_psnr_db for t in tasks if t.clip_psnr_db is not None]
    return {
        "tasks": len(tasks),
        "trials": n,
        "successes": wins,
        "failures": n - wins,
        "success_pct": 100 * wins / n,
        "mean_task_seconds": mean(t.task_seconds for t in tasks),
        "clip_psnr_db": mean(db) if db else None,
    }


def _outcomes(tasks: list[Task], limit: int | None = None) -> dict[TrialID, bool]:
    return {
        (t.suite, t.task_id, i): i not in t.failed_trials
        for t in tasks
        for i in range(t.trials if limit is None else min(limit, t.trials))
    }


def compare(reference: dict[TrialID, bool], candidate: dict[TrialID, bool]) -> dict:
    """Keep both directions of change. Never pair by CSV row order or drop keys."""
    if not reference or reference.keys() != candidate.keys():
        raise ValueError("paired outcome sets must contain the same nonempty trial keys")
    gained = sum(not win and candidate[k] for k, win in reference.items())
    lost = sum(win and not candidate[k] for k, win in reference.items())
    return {"trials": len(reference), "gained": gained, "lost": lost, "net": gained - lost}


def _profile(timing: dict[tuple[str, str, int], Timing]) -> dict:
    eager = timing["fastwam", "eager", 10]
    compiled = timing["fastwam", "compiled", 10]
    first = timing["optional_first", "compiled", 10]
    idm = timing["optional_idm", "compiled", 10]
    eager_core = eager.prefill_ms + eager.action_ms
    compiled_core = compiled.prefill_ms + compiled.action_ms
    no_kv = eager.no_kv_core_ms
    if no_kv is None:
        raise ValueError("missing no-cache core benchmark")
    return {
        "rows": [asdict(timing[key]) for key in TIMING_KEYS],
        "core_ms": {"eager_no_kv": no_kv, "eager_kv": eager_core, "compiled_kv": compiled_core},
        "speedups": {
            "kv_eager_core": no_kv / eager_core,
            "compile_cached_core": eager_core / compiled_core,
            "compile_action_only": eager.action_ms / compiled.action_ms,
            "combined_core": no_kv / compiled_core,
            "compile_cached_text_call": eager.cached_ms / compiled.cached_ms,
        },
        "optional_idm_over_first_latency": idm.cached_ms / first.cached_ms,
    }


def analyze(data_dir: Path | str = DEFAULT_DATA) -> dict:
    """Validate and analyze a complete export without any simulator dependencies."""
    task_table, timing = load_tables(Path(data_dir))
    groups = {name: [] for name in CONFIGS}
    for key in sorted(task_table):
        task = task_table[key]
        groups[task.run].append(task)
    runs = {}
    for name, tasks in groups.items():
        suites = {
            s: _summary([t for t in tasks if t.suite == s])
            for s in suites_for(name)
        }
        runs[name] = {**_summary(tasks), "suites": suites, "config": asdict(CONFIGS[name])}

    # Use only the matched Goal/Long subset of the pilot in the sweep table.
    arms = {name: [t for t in group if t.suite in PAIRED_SUITES]
            for name, group in groups.items() if name != "main"}
    baseline = _outcomes(arms["pilot"])
    ablations = {}
    for name, tasks in arms.items():
        ablations[name] = {
            **_summary(tasks),
            "goal_successes": runs[name]["suites"]["libero_goal"]["successes"],
            "long_successes": runs[name]["suites"]["libero_10"]["successes"],
            "vs_pilot": compare(baseline, _outcomes(tasks)),
        }

    main = runs["main"]
    return {
        "task_rows": len(task_table),
        "rollout_records": sum(t.trials for t in task_table.values()),
        "runs": runs,
        "main_wilson95_pct": wilson95(main["successes"], main["trials"]),
        "ablations": ablations,
        "optional_idm_vs_first": compare(
            _outcomes(groups["optional_first"]), _outcomes(groups["optional_idm"])
        ),
        "main_first_10_vs_pilot": compare(
            _outcomes(groups["pilot"]), _outcomes(groups["main"], limit=10)
        ),
        "timing": _profile(timing),
    }

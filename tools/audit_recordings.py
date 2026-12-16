"""Reconcile recording labels with the main task results, using trial IDs as keys."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re

from fastwam_eval.metrics import DEFAULT_DATA, TrialID
from fastwam_eval.records import load_tables

RECORDINGS = DEFAULT_DATA / "recordings.csv"
COLUMNS = ["suite", "task_id", "trial_id", "success", "frames"]


def _rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        try:
            if next(reader, None) != COLUMNS:
                raise ValueError("expected header " + ",".join(COLUMNS))
            for row in reader:
                if len(row) != len(COLUMNS):
                    raise ValueError("expected five fields")
                for field, value in zip(COLUMNS[1:], row[1:]):
                    if not re.fullmatch(r"0|[1-9][0-9]*", value):
                        raise ValueError(f"{field} must be a nonnegative integer")
                suite = row[0]
                task, trial, success, frames = map(int, row[1:])
                if success not in (0, 1):
                    raise ValueError("success must be 0 or 1")
                if frames == 0:
                    raise ValueError("frames must be positive")
                yield reader.line_num, (suite, task, trial), success, frames
        except (ValueError, csv.Error) as error:
            raise ValueError(f"{path.name}:{reader.line_num}: {error}") from error


def _score(successes: int, total: int) -> dict:
    return {"successes": successes, "total": total, "success_pct": 100 * successes / total}


def audit(recordings: Path = RECORDINGS) -> dict:
    """Compare all index rows with the published main-run ledger. Reject missing or conflicting keys."""
    tasks, _ = load_tables(DEFAULT_DATA)
    main = [t for t in tasks.values() if t.run == "main"]
    expected = {
        (t.suite, t.task_id, i): int(i not in t.failed_trials)
        for t in main
        for i in range(t.trials)
    }
    lengths: dict[TrialID, list[int]] = defaultdict(list)
    successes = total = 0
    for line, key, success, frames in _rows(recordings):
        if key not in expected:
            raise ValueError(f"{recordings.name}:{line}: unknown main trial {key}")
        if success != expected[key]:
            raise ValueError(f"{recordings.name}:{line}: label disagrees with tasks.csv for {key}")
        lengths[key].append(frames)
        successes += success
        total += 1

    missing = expected.keys() - lengths.keys()
    if missing:
        raise ValueError(f"missing {len(missing)} main trial(s), first key {min(missing)}")

    # Sorting counts gives an order-independent comparison. The CSV carries no chronology.
    duplicates = []
    for key, frames in sorted(lengths.items()):
        if len(frames) > 1:
            suite, task, trial = key
            duplicates.append({
                "suite": suite,
                "task_id": task,
                "trial_id": trial,
                "success": expected[key],
                "frame_counts": sorted(frames),
            })
    return {
        "recording_rows": _score(successes, total),
        "main_trials": _score(sum(expected.values()), len(expected)),
        "extra_rows": total - len(expected),
        "duplicate_keys": len(duplicates),
        "different_frame_counts": sum(len(set(d["frame_counts"])) > 1 for d in duplicates),
        "duplicates": duplicates,
    }


def render(result: dict) -> str:
    lines = ["LIBERO main run | Recording inventory vs. task results", ""]
    for name, key in (("Recording labels", "recording_rows"), ("Task results", "main_trials")):
        score = result[key]
        lines.append(
            f"{name:<20}{score['successes']:,} / {score['total']:,}   {score['success_pct']:.2f}%"
        )
    lines.extend([
        "",
        f"Extra recordings: {result['extra_rows']} across {result['duplicate_keys']} repeated trial keys",
        f"Repeated keys with differing frame counts: {result['different_frame_counts']}",
        "All labels agree with the task results. Equal lengths do not establish identical footage.",
    ])
    if result["duplicates"]:
        lines.extend(["", "Suite            Task    Trial    Outcome    Frame counts (sorted)"])
        for d in result["duplicates"]:
            counts = ", ".join(map(str, d["frame_counts"]))
            outcome = "pass" if d["success"] else "fail"
            lines.append(f"{d['suite']:<16} {d['task_id']:>4} {d['trial_id']:>8}    {outcome:<10} {counts}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=RECORDINGS,
                        help="recording CSV to compare against the bundled task outcomes")
    parser.add_argument("--json", action="store_true", help="emit the full audit as JSON")
    args = parser.parse_args()
    try:
        result = audit(args.recordings)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2) if args.json else render(result))


if __name__ == "__main__":
    main()

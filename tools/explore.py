"""Build a self-contained HTML view of matched LIBERO outcomes."""

import argparse
import json
from pathlib import Path

from fastwam_eval.metrics import DEFAULT_DATA
from fastwam_eval.records import CONFIGS, PAIRED_SUITES, TASKS_PER_SUITE, load_tables

TEMPLATE = Path(__file__).with_name("explorer.html")
DEFAULT_OUTPUT = TEMPLATE.resolve().parents[1] / "outputs" / "report.html"
MARKER = "__LIBERO_REPORT_DATA__"

# Short descriptions for the fixed benchmark task IDs, in suite order.
TASKS = {
    "libero_goal": (
        "Open the middle drawer",
        "Move the bowl onto the stove",
        "Place the wine bottle on the cabinet",
        "Open the top drawer and put the bowl inside",
        "Place the bowl on the cabinet",
        "Push the plate to the front of the stove",
        "Put the cream cheese in the bowl",
        "Turn on the stove",
        "Place the bowl on the plate",
        "Place the wine bottle on the rack",
    ),
    "libero_10": (
        "Put the soup and tomato sauce in the basket",
        "Put the cream cheese and butter in the basket",
        "Turn on the stove and place the moka pot on it",
        "Put the bowl in the bottom drawer and close it",
        "Put both mugs on their designated plates",
        "Place the book in the back of the caddy",
        "Put the white mug on the plate and pudding to its right",
        "Put the soup and cream cheese in the basket",
        "Place both moka pots on the stove",
        "Put the mug in the microwave and close the door",
    ),
}
LABELS = {
    "optional_first": "First frame",
    "optional_idm": "Generated video",
    "pilot": "Fast-WAM default",
    "steps_2": "2 denoising steps",
    "steps_5": "5 denoising steps",
    "steps_20": "20 denoising steps",
    "replan_5": "Replan every 5 actions",
    "replan_16": "Replan every 16 actions",
    "replan_32": "Replan every 32 actions",
    "shift_1": "Scheduler shift 1",
}


def build_payload(data_dir: Path) -> dict:
    tasks, profiles = load_tables(data_dir)
    main = [r for r in tasks.values() if r.run == "main"]
    runs = {}
    for key, label in LABELS.items():
        cfg = CONFIGS[key]
        # No isolated benchmark was collected at another prefix length or shift.
        measured = cfg.replan == 10 and cfg.shift == (5 if cfg.variant == "fastwam" else 1)
        timing = profiles[cfg.variant, "compiled", cfg.steps] if measured else None
        runs[key] = {
            "label": label,
            "ms": timing.cached_ms if timing else None,
            "config": f"{cfg.steps} steps · {cfg.replan} actions · shift {cfg.shift}",
        }

    def pairing(left: str, right: str) -> dict:
        # Each cell stores the two win bits, reference first and comparison second.
        matrices = {}
        for suite in PAIRED_SUITES:
            cells = []
            for task_id in range(TASKS_PER_SUITE):
                a = tasks[left, suite, task_id]
                b = tasks[right, suite, task_id]
                if a.trials != b.trials:
                    raise ValueError("incompatible trial counts")
                for i in range(a.trials):
                    cells.append(2 * (i not in a.failed_trials) + (i not in b.failed_trials))
            matrices[suite] = cells
        return {"left": left, "right": right, "matrices": matrices}

    return {
        "main": {"wins": sum(r.successes for r in main), "trials": sum(r.trials for r in main)},
        "tasks": TASKS,
        "runs": runs,
        "pairs": [
            pairing("optional_first", "optional_idm"),
            *(pairing("pilot", k) for k in CONFIGS if k not in ("main", "pilot")),
        ],
    }


def render(data_dir: Path = DEFAULT_DATA) -> str:
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(MARKER) != 1:
        raise ValueError("expected exactly one report data placeholder")
    data = json.dumps(build_payload(data_dir), allow_nan=False, separators=(",", ":"))
    # A raw script end tag would terminate even a non-executable JSON script.
    return template.replace(MARKER, data.replace("<", r"\u003c"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".html" or args.output.resolve() == TEMPLATE.resolve():
        parser.error("choose an HTML output file separate from the source template")
    try:
        page = render(args.data_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(page, encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

"""Command line for offline LIBERO analysis."""

import argparse
import json
from pathlib import Path

from .metrics import DEFAULT_DATA, analyze


def render(report: dict) -> str:
    main = report["runs"]["main"]
    pilot = report["runs"]["pilot"]
    low, high = report["main_wilson95_pct"]
    lines = [
        f"Fast-WAM | {report['task_rows']} task rows | {report['rollout_records']:,} rollout records",
        "",
        f"Main: {main['successes']:,}/{main['trials']:,} ({main['success_pct']:.2f}%)"
        f"   Wilson 95%: {low:.2f}% to {high:.2f}% (binomial approximation)",
        "Suite              Main wins    Success     Pilot wins",
    ]
    for name, suite in main["suites"].items():
        other = pilot["suites"][name]
        lines.append(
            f"{name:<17} {suite['successes']:>4}/{suite['trials']:<5} {suite['success_pct']:>7.2f}%"
            f"    {other['successes']:>4}/{other['trials']}"
        )
    lines.append(
        f"Pilot: {pilot['successes']}/{pilot['trials']} ({pilot['success_pct']:.2f}%)"
    )
    lines.extend([
        "",
        "Goal + Long | 100 trials each | gains and losses vs. the matched pilot",
        "Run              Goal  Long    Success  Gain  Loss  Mean s/task",
    ])
    for name, arm in report["ablations"].items():
        pair = arm["vs_pilot"]
        lines.append(
            f"{name:<16} {arm['goal_successes']:>4} {arm['long_successes']:>5}"
            f" {arm['success_pct']:>9.2f}% {pair['gained']:>5} {pair['lost']:>5}"
            f" {arm['mean_task_seconds']:>12.2f}"
        )
    pair = report["optional_idm_vs_first"]
    profile = report["timing"]
    lines.extend([
        "",
        f"Optional-IDM vs. first frame (same weights): {pair['gained']} gained,"
        f" {pair['lost']} lost, net {pair['net']:+d}/{pair['trials']}",
        f"Cached-text latency ratio (IDM / first): {profile['optional_idm_over_first_latency']:.2f}x",
        f"IDM clip PSNR including current frame: {report['runs']['optional_idm']['clip_psnr_db']:.2f} dB",
        "",
        "Mean latency (ms) | stages and whole model calls measured separately",
        "Variant          Execution  Steps    Video  Prefill   Action   Cached     Full",
    ])
    for r in profile["rows"]:
        lines.append(
            f"{r['variant']:<16} {r['execution']:<10} {r['steps']:>5} {r['video_ms']:>8.2f}"
            f" {r['prefill_ms']:>8.2f} {r['action_ms']:>8.2f}"
            f" {r['cached_ms']:>8.2f} {r['full_ms']:>8.2f}"
        )
    core, ratios = profile["core_ms"], profile["speedups"]
    lines.extend([
        "Cached = pre-encoded text. Full = text encoding included.",
        "",
        "Fast-WAM, 10 steps | no KV (eager) -> KV (eager) -> KV (compiled)",
        f"Core: {core['eager_no_kv']:.2f} -> {core['eager_kv']:.2f} ->"
        f" {core['compiled_kv']:.2f} ms ({ratios['combined_core']:.2f}x overall)",
        f"Core speedups: KV {ratios['kv_eager_core']:.2f}x,"
        f" then compilation {ratios['compile_cached_core']:.2f}x",
        f"Compilation: action loop {ratios['compile_action_only']:.2f}x,"
        f" cached-text model call {ratios['compile_cached_text_call']:.2f}x",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and summarize Fast-WAM LIBERO results.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA,
                        help="directory with tasks.csv and timing.csv")
    parser.add_argument("--json", action="store_true", help="emit structured results on stdout")
    args = parser.parse_args()
    try:
        result = analyze(args.data_dir)
        output = json.dumps(result, indent=2, allow_nan=False) if args.json else render(result)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    print(output)


if __name__ == "__main__":
    main()

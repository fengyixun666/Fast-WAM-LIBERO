"""Render both Fast-WAM sensitivity sweeps from the validated, matched trials."""

from html import escape
from pathlib import Path

from fastwam_eval import analyze


TARGET = Path(__file__).resolve().parents[1] / "assets" / "tradeoffs.svg"
INK, MUTED, TEAL, ORANGE = "#142c43", "#475e73", "#007c73", "#c64728"
W, H = 1120, 526
TRACK = 188


def series(report):
    # This pilot entry contains only Goal and Long. Reuse it in both sweeps.
    arms = report["ablations"]
    times = {r["steps"]: r["cached_ms"] for r in report["timing"]["rows"]
             if r["variant"] == "fastwam" and r["execution"] == "compiled"}

    def arm(name, k):
        entry = arms["pilot" if k == 10 else f"{name}_{k}"]
        if entry["trials"] != 200 or entry["tasks"] != 20:
            raise ValueError("Expected 20 tasks with 200 matched trials")
        return entry["successes"]

    return ([(n, arm("steps", n), times[n]) for n in (2, 5, 10, 20)],
            [(k, arm("replan", k)) for k in (5, 10, 16, 32)])


def render():
    report = analyze()
    denoise, replan = series(report)
    _, wins, five = denoise[1]
    _, baseline, ten = denoise[2]
    reduction = 100 * (1 - five / ten)
    pair = report["ablations"]["steps_5"]["vs_pilot"]
    title = f"Five denoising steps used {reduction:.1f}% less model time than ten"
    description = (
        "Original Fast-WAM weights, 200 matched Goal and Long rollouts per setting. "
        "Separate compiled call timings with pre-encoded text. "
        + " ".join(f"{n} denoising steps: {t:.2f} ms, {v}/200." for n, v, t in denoise)
        + " " + " ".join(f"Replan after {n} actions: {v}/200." for n, v in replan)
    )
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'role="img" aria-labelledby="title desc" font-family="Arial, Liberation Sans, sans-serif">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(description)}</desc>',
    ]

    def text(x, y, value, size=19, fill=INK, bold=False, align="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{fill}" text-anchor="{align}" '
                   f'font-size="{size}" font-weight="{700 if bold else 400}">{escape(str(value))}</text>')

    def rect(x, y, width, height, fill):
        svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{fill}"/>')

    rect(0, 0, W, H, "#f4f7fa")
    text(40, 39, "FAST-WAM   /   ORIGINAL CHECKPOINT", 17, TEAL, True)
    text(1080, 39, "LIBERO   •   GOAL + LONG   /   200 TRIALS PER SETTING", 17, MUTED, True, "end")
    text(40, 86, title, 35, INK, True)
    rect(40, 106, 1040, 1, "#b5c7d9")
    rect(560, 128, 1, 278, "#b5c7d9")

    for x, panel, heading, fixed, unit, scale in (
        (40, "A", "Denoising steps", "Replan after 10 actions", "Steps", "Call time  ·  0–160 ms"),
        (590, "B", "Replanning interval", "Use 10 denoising steps", "Actions", "Wins  ·  0–200"),
    ):
        text(x, 147, panel, 24, TEAL, True)
        text(x+35, 147, heading, 24, INK, True)
        text(x, 176, fixed, 19, MUTED)
        text(x, 215, unit, 17, MUTED, True)
        text(x+78, 215, scale, 17, MUTED, True)
        if panel == "A":
            text(x+348, 215, "ms", 17, MUTED, True, "end")
        else:
            rect(x+279, 201, 12, 12, ORANGE)
            text(x+299, 215, "Fails", 17, MUTED)
        text(x+406, 215, "Wins", 17, MUTED, True, "end")
        text(x+490, 215, "Rate", 17, MUTED, True, "end")

    for i, (n, won, elapsed) in enumerate(denoise):
        y = 253 + i*47
        color = TEAL if n == 5 else INK
        text(67, y, n, 23, color, True, "middle")
        rect(118, y-15, TRACK, 14, "#dae5ee")
        rect(118, y-15, round(TRACK*elapsed/160, 3), 14, color)
        text(388, y, f"{elapsed:.2f}", 21, color, True, "end")
        text(446, y, won, 21, color, False, "end")
        text(530, y, f"{won/2:.1f}%", 21, color, True, "end")

    for i, (n, won) in enumerate(replan):
        y = 253 + i*47
        color = TEAL if n == 10 else INK
        text(621, y, n, 23, color, True, "middle")
        rect(668, y-15, TRACK, 14, ORANGE)
        rect(668, y-15, round(TRACK*won/200, 3), 14, color)
        text(927, y, 200-won, 21, ORANGE, True, "end")
        text(996, y, won, 21, color, False, "end")
        text(1080, y, f"{won/2:.1f}%", 21, color, True, "end")

    rect(40, 423, 1040, 1, "#b5c7d9")
    text(40, 457, f"5 vs 10 steps   •   {wins} vs {baseline} wins   •   {pair['gained']} gained, {pair['lost']} lost", 19, TEAL, True)
    text(590, 457, f"32 vs 10 actions   •   {baseline-replan[-1][1]} fewer wins", 19, INK, True)
    text(40, 496, "Timing measured separately on one A800 with pre-encoded text. Mean over 20 compiled calls after 5 warm-ups.", 18, MUTED)
    return "\n".join([*svg, "</svg>", ""])


if __name__ == "__main__":
    TARGET.write_bytes(render().encode("utf-8"))

"""Generate the README figure using only the data bundled in this repository."""
import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "assets" / "overview.svg"


def table(name):
    with (ROOT / "data" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class Figure:
    def __init__(self, background, title, description):
        self.parts = [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 466" width="1120" height="466" role="img">',
            f'<title>{escape(title)}</title>', f'<desc>{escape(description)}</desc>'
        ]
        self.box(0, 0, 1120, 466, background)

    def box(self, x, y, w, h, color, radius=0):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color}"/>')

    def text(self, x, y, s, size, color, weight=400, align="start"):
        self.parts.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
            f'font-family="Arial, Liberation Sans, sans-serif" text-anchor="{align}">{escape(str(s))}</text>'
        )

    def svg(self):
        return "\n".join([*self.parts, "</svg>", ""])


def render():
    samples = table("tasks.csv")
    timings = table("timing.csv")
    variants = ("optional_first", "optional_idm")
    runs = {}
    for key in variants:
        by_task = {(r["suite"], int(r["task_id"])): set(map(int, r["failed_trials"].split()))
                   for r in samples if r["run"] == key}
        runs[key] = [i not in by_task[suite, task]
                     for suite in ("libero_goal", "libero_10") for task in range(10) for i in range(10)]
    pairs = list(zip(*runs.values()))
    calls = [next(float(r["cached_ms"]) for r in timings
                  if r["variant"] == v and r["execution"] == "compiled" and r["steps"] == "10")
             for v in variants]

    ink, muted, accent, red = "#142c43", "#475e73", "#007c73", "#c64728"
    colors = {(True, True): "#bbcddd", (False, False): "#33465c",
              (False, True): accent, (True, False): red}
    fig = Figure("#f4f7fa", "Fast-WAM on LIBERO", "Same Optional-IDM weights, 200 matched outcomes.")
    fig.text(42, 45, "FAST-WAM    /    OPTIONAL-IDM", 16, accent, 700)
    fig.text(1076, 45, "LIBERO     •     GOAL + LONG", 15, muted, 700, "end")
    fig.text(40, 98, "What changed when the policy generated video?", 36, ink, 700)
    fig.box(42, 122, 1035, 1, "#b5c7d9")
    fig.text(42, 163, "200 paired outcomes", 22, ink, 700)
    fig.text(342, 162, "Goal", 15, muted, 700, "middle")
    fig.text(551, 162, "Long", 15, muted, 700, "middle")
    labels = ("Both succeed", "Both fail", "Gained", "Lost")
    for i, (state, color) in enumerate(colors.items()):
        fig.box(42, 201 + i*42, 14, 14, color, 2)
        fig.text(67, 214 + i*42, labels[i], 17, ink)
        fig.text(221, 214 + i*42, pairs.count(state), 18, ink, 700, "end")
    for pos, state in enumerate(pairs):
        suite, cell = divmod(pos, 100)
        task, trial = divmod(cell, 10)
        fig.box(249 + 209*suite + 19*task, 183 + 19*trial, 16, 16, colors[state], 3)
    fig.box(675, 150, 1, 232, "#b5c7d9")
    fig.text(710, 163, "Mean model call", 22, ink, 700)
    for i, (variant, label) in enumerate(zip(variants, ("First frame", "Generated video"))):
        y = 206 + i*89
        fig.text(710, y, label, 17, muted, 700)
        fig.text(1075, y, f"{sum(runs[variant])}/200", 17, ink, 700, "end")
        fig.box(710, y+15, round(243*calls[i]/max(calls), 2), 18, [ink, accent][i], 2)
        fig.text(1075, y+31, f"{calls[i]:.2f} ms", 18, ink, 700, "end")
    delta = sum(runs[variants[1]]) - sum(runs[variants[0]])
    fig.text(710, 374, f"{calls[1]/calls[0]:.2f}× latency    /    {delta:+d} net success", 21, accent, 700)
    fig.box(42, 402, 1035, 1, "#b5c7d9")
    fig.text(42, 438, "Columns are tasks, rows are trial indices. Timing is a separate A800 benchmark with cached text.", 17, muted)
    return fig.svg()


if __name__ == "__main__":
    TARGET.write_bytes(render().encode("utf-8"))

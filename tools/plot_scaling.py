"""
Render the scaling-sweep numbers (scaling.json) into presentation figures.

Reads the JSON written by bench_scaling.py and produces two PNGs under
presentation_assets/:

    scaling_fps.png     -- fps before / during / after cut vs tetrahedron count
    scaling_cost.png    -- GPU memory, cut-setup time, tetgen time vs tets

The x-axis is tetrahedron count everywhere so the three panels read as one
scaling story. Colours follow the data-viz categorical order (blue / orange /
aqua) so the three fps series stay colourblind-distinct.

Usage:
    python My_tests/plot_scaling.py                 # reads scaling.json at repo root
    python My_tests/plot_scaling.py --json foo.json --out-dir figs
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# --- data-viz palette (light surface) ---
SURFACE  = "#fcfcfb"
INK      = "#0b0b0b"
INK_2    = "#52514e"
MUTED    = "#898781"
GRID     = "#e1e0d9"
BLUE     = "#2a78d6"   # slot 1
ORANGE   = "#eb6834"   # slot 2
AQUA     = "#1baf7a"   # slot 3

plt.rcParams.update({
    "figure.facecolor":  SURFACE,
    "axes.facecolor":    SURFACE,
    "axes.edgecolor":    "#c3c2b7",
    "axes.labelcolor":   INK_2,
    "axes.titlecolor":   INK,
    "xtick.color":       MUTED,
    "ytick.color":       MUTED,
    "text.color":        INK,
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Segoe UI", "DejaVu Sans", "Arial"],
    "axes.grid":         True,
    "grid.color":        GRID,
    "grid.linewidth":    0.8,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})


def _thousands(x, _pos):
    return f"{x/1000:.0f}k" if x >= 1000 else f"{x:.0f}"


def _style_axis(ax):
    ax.xaxis.set_major_formatter(FuncFormatter(_thousands))
    ax.set_xlabel("tetrahedra", fontsize=10)
    ax.tick_params(length=0, labelsize=9)
    ax.set_axisbelow(True)


def _label_points(ax, xs, ys, labels, placements=None, color=MUTED):
    """placements: optional list of (dx, dy, ha) per point; default centred above."""
    if placements is None:
        placements = [(0, 6, "center")] * len(labels)
    for x, y, lab, (dx, dy, ha) in zip(xs, ys, labels, placements):
        ax.annotate(lab, (x, y), textcoords="offset points", xytext=(dx, dy),
                    ha=ha, fontsize=7.5, color=color)


def plot_fps(rows, out):
    xs = [r["tets"] for r in rows]
    labels = [r["label"].replace(" (stress)", "") for r in rows]

    # Match scaling_cost.png width (12.6") so the two figures stack as an even
    # pair in the deck's two wide placeholder boxes.
    fig, ax = plt.subplots(figsize=(12.6, 4.6), dpi=200)
    series = [
        ("before_fps", "before cut", BLUE,   "o"),
        ("during_fps", "during cut", ORANGE, "s"),
        ("after_fps",  "after cut",  AQUA,   "^"),
    ]
    for key, name, color, marker in series:
        ys = [r[key] for r in rows]
        ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=6,
                markerfacecolor=color, markeredgecolor=SURFACE,
                markeredgewidth=1.2, label=name, zorder=3)

    # Direct-label the far-right value of each series instead of leaning on the legend alone.
    for key, name, color, _m in series:
        ax.annotate(f"{rows[-1][key]:.0f}", (xs[-1], rows[-1][key]),
                    textcoords="offset points", xytext=(10, 0), va="center",
                    fontsize=9, fontweight="bold", color=color)

    ax.set_ylabel("frames per second", fontsize=10)
    ax.set_ylim(0, 48)
    ax.set_title("Physics throughput vs model size", fontsize=13,
                 fontweight="bold", loc="left", pad=12)
    _style_axis(ax)
    # De-crowd the small-mesh cluster: liver/sphere sit ~1k tets apart, cow/teapot
    # ~5k apart, so push them left/right rather than all centred.
    place = {"liver":     (-4, 9, "right"),
             "sphere":    (5, 9, "left"),
             "cow":       (-3, 9, "right"),
             "teapot":    (5, 9, "left")}
    placements = [place.get(lab, (0, 9, "center")) for lab in labels]
    _label_points(ax, xs, [r["before_fps"] for r in rows], labels, placements)
    ax.legend(frameon=False, fontsize=9, loc="lower left", ncol=3,
              bbox_to_anchor=(0, -0.02))
    ax.margins(x=0.06)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def plot_cost(rows, out):
    xs = [r["tets"] for r in rows]
    labels = [r["label"].replace(" (stress)", "") for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2), dpi=200)

    panels = [
        ("gpu_state_mb", "GPU memory (MB)", "GPU memory scales linearly", BLUE),
        ("cut_setup_s",  "seconds",          "Cut-setup cost",             ORANGE),
        ("tetgen_s",     "seconds",          "One-off tetgen time",        AQUA),
    ]
    for ax, (key, ylab, title, color) in zip(axes, panels):
        ys = [r[key] for r in rows]
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=5,
                markerfacecolor=color, markeredgecolor=SURFACE,
                markeredgewidth=1.1, zorder=3)
        ax.set_ylabel(ylab, fontsize=10)
        ax.set_title(title, fontsize=12, fontweight="bold", loc="left", pad=10)
        ax.set_ylim(bottom=0)
        _style_axis(ax)

    # Anchor the memory-linear claim: annotate the smallest and largest points.
    ax0 = axes[0]
    _label_points(ax0, [xs[0], xs[-1]],
                  [rows[0]["gpu_state_mb"], rows[-1]["gpu_state_mb"]],
                  [f"{rows[0]['gpu_state_mb']:.0f} MB",
                   f"{rows[-1]['gpu_state_mb']:.0f} MB"],
                  placements=[(6, 6, "left"), (-6, 8, "right")])

    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    p = argparse.ArgumentParser(description="Plot scaling-sweep results")
    repo = Path(__file__).resolve().parent.parent
    p.add_argument("--json", default=str(repo / "scaling.json"))
    p.add_argument("--out-dir", default=str(repo / "presentation_assets"))
    args = p.parse_args()

    rows = json.loads(Path(args.json).read_text())
    rows = [r for r in rows if not r.get("error") and r.get("tets")]
    rows.sort(key=lambda r: r["tets"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    plot_fps(rows, out_dir / "scaling_fps.png")
    plot_cost(rows, out_dir / "scaling_cost.png")


if __name__ == "__main__":
    main()

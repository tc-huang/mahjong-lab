# /// script
# requires-python = ">=3.13"
# dependencies = ["matplotlib"]
# ///
"""Plot the tile's height through one TrayRect episode on MuJoCo C and MuJoCo-Warp.

Reads the two CSVs that env.lightbox.newton.trace_tray_place writes and
draws them on one axis, with the place's phases shaded. Labels are in
Traditional Chinese, for the notes; it uses a CJK font from macOS.

Usage:
    uv run scripts/newton/plot_tray_place.py CPU.csv WARP.csv OUT.png
"""

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

CJK_FONTS = (
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
)
# The data-viz reference palette, light mode.
SURFACE, INK, INK_2, MUTED, GRID, BAND = (
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#8a8984",
    "#e6e5e0",
    "#f1f0ec",
)
BLUE, ORANGE = "#2a78d6", "#eb6834"
PHASES = {"lower": "放下", "release": "放手", "retreat": "退出"}
# The tray's floor_m: below this the tile is through the floor.
FLOOR_MM = 3.0


def use_cjk_font():
    for path in CJK_FONTS:
        try:
            font_manager.fontManager.addfont(path)
        except (OSError, RuntimeError):
            continue
        name = font_manager.FontProperties(fname=path).get_name()
        plt.rcParams["font.family"] = [name, "sans-serif"]
        plt.rcParams["axes.unicode_minus"] = False
        return
    raise SystemExit("no CJK font found; edit CJK_FONTS")


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return (
        [float(r["t"]) for r in rows],
        [float(r["tile_above_seat_mm"]) for r in rows],
        [r["phase"] for r in rows],
    )


def main():
    cpu_csv, warp_csv, out = sys.argv[1:4]
    use_cjk_font()
    t, cpu, phases = load(cpu_csv)
    t_warp, warp, _ = load(warp_csv)
    end = t[-1]

    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for key, label in PHASES.items():
        span = [time for time, phase in zip(t, phases) if phase == key]
        if span:
            ax.axvspan(span[0], span[-1], color=BAND, zorder=0, lw=0)
            ax.text(
                (span[0] + span[-1]) / 2,
                38.5,
                label,
                ha="center",
                va="top",
                fontsize=9,
                color=INK_2,
            )
    ax.axhline(0, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(0.1, 0.8, "坐進凹槽的高度", ha="left", va="bottom", fontsize=9, color=INK_2)
    ax.axhline(-FLOOR_MM, color=MUTED, lw=1, ls=(0, (1, 2)), zorder=1)
    ax.text(
        0.1,
        -FLOOR_MM - 0.8,
        f"低於這條線：已穿過 {FLOOR_MM:g} mm 的托盤底板",
        ha="left",
        va="top",
        fontsize=9,
        color=INK_2,
    )
    ax.plot(t, cpu, color=BLUE, lw=2, zorder=3, solid_capstyle="round")
    ax.plot(t_warp, warp, color=ORANGE, lw=2, zorder=3, solid_capstyle="round")
    ax.text(
        end - 0.05,
        cpu[-1] + 1.6,
        "MuJoCo C（Newton 範例）：坐好",
        color=INK,
        fontsize=9.5,
        ha="right",
        va="bottom",
    )
    ax.text(
        end - 0.05,
        warp[-1] + 1.6,
        "MuJoCo-Warp（Isaac Lab 的 newton_mjwarp）：穿過底板",
        color=INK,
        fontsize=9.5,
        ha="right",
        va="bottom",
    )
    ax.set_xlim(0, end)
    ax.set_ylim(min(-26, min(warp) - 4), 40)
    ax.set_xlabel("時間（s）", color=INK_2, fontsize=10)
    ax.set_ylabel("牌中心相對坐好高度（mm）", color=INK_2, fontsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.set_title(
        "同一個場景、同一個 policy，只換求解器：TrayRect 第 0 回合",
        loc="left",
        fontsize=12,
        color=INK,
        pad=10,
    )
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Firing patterns of representative final states (exploratory, 2026-10-24).

For each example (N = 100; firing times from analysis/firing_gaps/s9_firing_summary.json, written by
scripts/firing_gaps_summary.py; branch 3B from analysis/splay_indices.json):
  left : phase circle - cluster k at angle 2 pi t_k / T (firing order counter-clockwise from the top), marker area
         proportional to its population;
  right: raster - one row per cluster in firing order, a vertical tick at each firing over two periods.
Clusters whose firing follows or precedes a neighbour by at most T/(2n) (one firing volley) are drawn in the second
colour. Output: analysis/firing_gaps/firing_patterns.png and .pdf
"""
from pathlib import Path
import json

import matplotlib
import matplotlib.lines
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, INK2, SINGLE, GROUP, GRID = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834", "#e4e3df"
# (eps, eps K, sizes in firing order, label)
EXAMPLES = [
    (.35, -.6, [32, 34, 34], "3 clusters: splay-like"),
    (.25, -1.2, [20, 22, 17, 24, 17], "5 clusters: splay-like"),
    (.35, -1.0, [25, 9, 31, 12, 23], "5 clusters: intermediate"),
    (.3, -1.0, [20, 7, 18, 16, 7, 20, 12], "7 clusters: intermediate"),
    (.4, -1.0, [18, 35, 9, 38], "4 clusters: two volleys"),
    (.4, -1.2, [32, 4, 39, 25], "4 clusters: three volleys"),
    (.25, -.9, [21, 17, 25, 11, 25, 1], "6 clusters: five volleys"),
]


def find(rows, eps, q, sizes):
    for r in rows:
        if abs(r["eps"] - eps) < 1e-9 and abs(r["q"] - q) < 1e-9 and r["sizes_firing_order"] == sizes:
            return r
    raise KeyError((eps, q, sizes))


def main():
    rows = json.loads((ROOT / "analysis/firing_gaps/s9_firing_summary.json").read_text())["rows"]
    cases = []
    for eps, q, sizes, lab in EXAMPLES:
        r = find(rows, eps, q, sizes)
        cases.append((sizes, r["intervals_over_T"], f"{lab}\n" + rf"$\varepsilon$={eps:g}, $\varepsilon K$={q:g}, g$_{{\min}}$={r['g_min']:.2f}"))
    b = json.loads((ROOT / "analysis/splay_indices.json").read_text())["3B (12:43:45), K=-6.5"]
    gb = 3 * min(b["intervals_over_T"])
    cases.append((b["sizes_firing_order"], b["intervals_over_T"],
                  "3 clusters: branch 3B (paper 1)\n" + rf"$\varepsilon$=0.3, $K$=$-$6.5, g$_{{\min}}$={gb:.3f}"))

    fig, ax = plt.subplots(len(cases), 2, figsize=(7.2, 1.55 * len(cases)), gridspec_kw=dict(width_ratios=[1, 3.2]))
    for i, (sizes, D, lab) in enumerate(cases):
        n = len(sizes)
        D = np.asarray(D)
        t = np.r_[0, np.cumsum(D)[:-1]]  # firing phases in units of T, first cluster at 0
        thr = .5 / n
        grouped = np.array([D[k] <= thr or D[k - 1] <= thr for k in range(n)])  # gap after k or before k is small
        col = np.where(grouped, GROUP, SINGLE)
        p = np.asarray(sizes) / 100
        # phase circle
        a = ax[i, 0]
        th = np.linspace(0, 2 * np.pi, 200)
        a.plot(np.cos(th), np.sin(th), color=GRID, lw=1)
        ang = np.pi / 2 + 2 * np.pi * t  # counter-clockwise from the top
        a.scatter(np.cos(ang), np.sin(ang), s=900 * p, c=col, edgecolors="#fcfcfb", linewidths=1, zorder=3)
        # one label per volley: consecutive clusters closer than T/(2n) are labelled together ("12+43")
        start = int(np.argmax(D))  # a large gap precedes the next cluster
        order = [(start + 1 + j) % n for j in range(n)]
        vol = [[order[0]]]
        for u, v in zip(order[:-1], order[1:]):
            (vol[-1].append(v) if D[u] <= thr else vol.append([v]))
        for g in vol:
            phi = np.pi / 2 + 2 * np.pi * np.mean(np.unwrap([2 * np.pi * t[k] for k in g])) / (2 * np.pi)
            a.text(1.45 * np.cos(phi), 1.45 * np.sin(phi), "+".join(str(sizes[k]) for k in g), ha="center", va="center",
                   fontsize=6.5, color=INK2)
        a.set_xlim(-1.75, 1.75)
        a.set_ylim(-1.75, 1.75)
        a.set_aspect("equal")
        a.axis("off")
        # raster over two periods
        a = ax[i, 1]
        for k in range(n):
            y = n - 1 - k
            for c in (0, 1):
                a.plot([t[k] + c, t[k] + c], [y - .38, y + .38], color=col[k], lw=1.6 + 5 * p[k], solid_capstyle="butt")
        a.set_yticks(range(n))
        a.set_yticklabels([str(s) for s in sizes][::-1], fontsize=6.5, color=INK2)
        a.set_xlim(-.05, 2.0)
        a.set_ylim(-.7, n - .3)
        for c in (0, 1, 2):
            a.axvline(c, color=GRID, lw=.6, zorder=0)
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)
        a.spines["bottom"].set_color(INK2)
        a.tick_params(axis="x", colors=INK2, labelsize=7)
        a.tick_params(axis="y", length=0)
        a.set_title(lab, loc="left", fontsize=7.5, color=INK, pad=3)
        if i < len(cases) - 1:
            a.set_xticklabels([])
    ax[-1, 1].set_xlabel("time / period (two periods; rows: clusters in firing order, labelled by population)", fontsize=7.5,
                         color=INK)
    h = [matplotlib.lines.Line2D([], [], color=SINGLE, lw=3, label="fires alone"),
         matplotlib.lines.Line2D([], [], color=GROUP, lw=3, label=r"fires within $T/(2n)$ of a neighbour (one volley)")]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, .985), h_pad=.6)
    out = ROOT / "analysis/firing_gaps/firing_patterns"
    fig.savefig(f"{out}.png", dpi=200, facecolor="#fcfcfb")
    fig.savefig(f"{out}.pdf", facecolor="#fcfcfb")
    print("saved", out)


if __name__ == "__main__":
    main()

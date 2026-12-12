#!/usr/bin/env python3
"""Consolidated Chaos manuscript (paper123), 2026-12-12: Fig. 3 (approach to the period-doubled saddle along the
bisection line) redrawn for one column. Stored data only, as scripts/report_three_bisection.py (paper 1, Fig. 4):
  analysis/three_basin_bisection/tol2e-12/{endpoint_low,mid03,mid07,mid15}.npz (t, distances: d_j at the section
  crossings), trials.json (a: position c on the initial line; status: rest or cycle), setup.npz (saddle period T_s
  as the last entry of 'saddle', Floquet multipliers 'eigenvalues'; lambda_u^c = ln max|mu| / T_s).
Changes from the figure of paper 1: one-column size and larger lettering; the legend gives c and the outcome instead of
the internal trial names (endpoint_low, mid03, mid07, mid15); a dashed guide of slope lambda_u^c is added. mid15 is the
trial with the smallest minimum distance, selected as in report_three_bisection.py.

  python3 scripts/paper123_fig_section_approach.py -> analysis/paper123_figs/fig_section_approach.{pdf,png}
"""
from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "analysis/three_basin_bisection/tol2e-12"
OUT = ROOT / "analysis/paper123_figs"
COL = ["#2370cd", "#c85014", "#2a9d4a", "#7a3fb0"]
OUTCOME = {"rest": "rest", "cycle": "oscillation"}


def sci(c):
    if c == -1e-4:
        return r"$-10^{-4}$"
    if c == 1.312255859375e-07:
        return r"$\simeq 1.3123\times10^{-7}$"
    m, e = f"{c:.6e}".split("e")
    return rf"${float(m):g}\times10^{{{int(e)}}}$"


def main():
    trials = {r["label"]: r for r in json.loads((D / "trials.json").read_text())}
    best = min(trials.values(), key=lambda r: r["min_section_distance"])["label"]
    assert best == "mid15"
    setup = np.load(D / "setup.npz")
    rate = float(np.log(max(abs(setup["eigenvalues"]))) / float(setup["saddle"][-1]))
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for col, lab in zip(COL, ("endpoint_low", "mid03", "mid07", best)):
        d = np.load(D / f"{lab}.npz")
        r = trials[lab]
        c = sci(r["a"])
        c = c if c.startswith(r"$\simeq") else "= " + c
        ax.semilogy(d["t"], d["distances"], "o", ms=1.8, mew=0, color=col,
                    label=rf"$c$ {c} ({OUTCOME[r['status']]})")
    d = np.load(D / f"{best}.npz")
    t0 = float(d["t"][np.argmin(d["distances"])])
    tt = np.array([t0 + 80, t0 + 520])
    ax.semilogy(tt, 2e-8 * np.exp(rate * (tt - tt[0])), "--", color="0.25", lw=0.9)
    xa = tt[0] + 340
    ax.annotate(r"slope $\lambda_u^{\rm c}$", xy=(xa, 2e-8 * np.exp(rate * (xa - tt[0]))), xytext=(720, 1.5e-5),
                fontsize=7.5, color="0.25", ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color="0.4", lw=0.6, shrinkA=1, shrinkB=2))
    ax.axhline(1e-3, color="0.5", ls=":", lw=0.9)
    ax.set_xlim(0, 1500)
    ax.set_xlabel("time", fontsize=9)
    ax.set_ylabel(r"distance $d_j$ to the saddle orbit", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.2, lw=0.5)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right", handletextpad=0.2, markerscale=2.2)
    fig.tight_layout(pad=0.3)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_section_approach.{ext}", dpi=300)
    print("rate", rate, "->", OUT / "fig_section_approach.pdf")


if __name__ == "__main__":
    main()

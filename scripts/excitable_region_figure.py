#!/usr/bin/env python3
"""Draft figure for paper 1 (2026-11-05, author's proposal): the (beta, gamma) region where the uncoupled element
x' = (x - x^3/3 - y)/eps, y' = eps (x + beta - gamma y) has a unique equilibrium that is linearly stable for every
eps > 0, with paper 1's point (beta, gamma) = (0.7, 0.5). No integration: roots of the cubic only.

Unique equilibrium: one real root of x - x^3/3 - (x + beta)/gamma = 0. Jacobian trace (1 - x*^2)/eps - eps gamma,
determinant 1 - gamma (1 - x*^2). Stable for every eps  <=>  |x*| > 1 (then det > 0 too); on the left branch the
boundary x* = -1 is the line beta = 1 - 2 gamma / 3. If |x*| < 1 (and det > 0), stable only for eps > eps_c with
eps_c^2 = (1 - x*^2)/gamma; contours of eps_c (0.4, 1, 2; 2 added at the author's suggestion; 10 lies at gamma < 0.01, too close to the axis) are drawn, labelled by eps (at that eps the equilibrium is stable to the right of the curve;
labels changed 2026-11-05 at the author's remark that 'eps > eps_c' was hard to read).
  -> analysis/excitable_region/excitable_region_beta_gamma.{pdf,png,svg}
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/excitable_region"


def roots(b, g):
    r = np.roots([-1 / 3, 0, 1 - 1 / g, -b / g])
    return np.sort(r[abs(r.imag) < 1e-9].real)


def main():
    B = np.linspace(0, 1.5, 601)
    G = np.linspace(0.005, 1.4, 559)
    cls = np.zeros((len(G), len(B)))   # 0: several equilibria, 1: unique and stable for every eps, 2: unique, |x*| < 1
    epc = np.full_like(cls, np.nan)
    for i, g in enumerate(G):
        for j, b in enumerate(B):
            x = roots(b, g)
            if len(x) != 1:
                continue
            x = x[0]
            if abs(x) > 1:
                cls[i, j] = 1
            elif 1 - g * (1 - x * x) > 0:
                cls[i, j] = 2
                epc[i, j] = np.sqrt((1 - x * x) / g)
            else:
                cls[i, j] = 3   # unstable for every eps (det < 0)
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.contourf(B, G, cls == 1, levels=[.5, 1.5], colors=["#c9dcea"])
    ax.contourf(B, G, cls == 0, levels=[.5, 1.5], colors=["#e4e4e4"])
    cs = ax.contour(B, G, epc, levels=[0.4, 1.0, 2.0], colors="0.35", linewidths=0.8, linestyles="--")
    for lev, seg in zip(cs.levels, cs.allsegs):   # label each contour next to it
        v = np.concatenate(seg)
        if lev < 2:
            q = v[np.argmin(abs(v[:, 1] - (1.0 if lev < 1 else 0.62)))]
            ax.text(q[0] - 0.02, q[1], rf"$\varepsilon={lev:g}$", fontsize=7, color="0.3", ha="right", va="center")
        else:
            q = v[np.argmin(abs(v[:, 0] - 0.3))]
            ax.text(q[0], q[1] + 0.02, rf"$\varepsilon={lev:g}$", fontsize=7, color="0.3", ha="center", va="bottom")
    gg = np.linspace(0, 1.4, 50)
    ax.plot(1 - 2 * gg / 3, gg, color="#2b5d7d", lw=1.2)
    ax.plot(0.7, 0.5, "o", ms=6, mfc="#b2182b", mec="white", mew=1)
    ax.annotate(r"$(\beta,\gamma)=(0.7,0.5)$", (0.7, 0.5), (0.78, 0.36), fontsize=8,
                arrowprops=dict(arrowstyle="-", color="0.3", lw=0.6))
    ax.text(1.12, 0.55, "stable for\nevery $\\varepsilon$", fontsize=8, ha="center")
    ax.text(0.03, 0.065, "stable only for large $\\varepsilon$:\nright of the dashed curve for that $\\varepsilon$",
            fontsize=7, ha="left", va="center")
    ax.annotate("three equilibria", (0.07, 1.25), (0.25, 1.3), fontsize=8, va="center",
                arrowprops=dict(arrowstyle="-", color="0.3", lw=0.6))
    ax.text(0.56, 0.75, r"$x_*=-1$", fontsize=7, color="#2b5d7d", rotation=-47)
    ax.set_xlim(0, 1.5); ax.set_ylim(0, 1.4)
    ax.set_xlabel(r"$\beta$"); ax.set_ylabel(r"$\gamma$")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"excitable_region_beta_gamma.{ext}", dpi=220)
    xs = roots(0.7, 0.5); xt = roots(0.5, 0.7)
    print("x* at (0.7,0.5):", xs, " at (beta,gamma)=(0.5,0.7):", xt, "eps_c", np.sqrt((1 - xt[0] ** 2) / 0.7))


if __name__ == "__main__":
    main()

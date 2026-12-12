#!/usr/bin/env python3
"""Consolidated Chaos manuscript (paper123), 2026-12-09: the subcritical period doubling of branch C (paper 1, Figs. 2
and 3) redrawn in one figure with the coupling as eps*K (eps = 0.3), as in the consolidated text. Stored data only:
  (a) analysis/three_doubled_branch/dense_sign1_tol2e-12/results.json (20 doubled orbits; K, amplitude_coordinate) and
      confirmed_sign1_tol2e-12/critical.json (K_PD), as scripts/report_three_doubled_branch.py;
  (b), (c) analysis/three_flip_scaling/points.json (first 8 rows, as scripts/three_flip_scaling.py: deltaK = K_PD - K,
      mean section distance D, multiplier ratio (mu_s - 1)/[4 (1 + mu_p)]).
The coupling values are multiplied by eps = 0.3; D and the ratio are unchanged, and the fitted exponent of D against
the coupling distance does not depend on the factor.

  python3 scripts/paper123_fig_saddle_pd.py -> analysis/paper123_figs/fig_saddle_pd.{pdf,png}
"""
from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "analysis/three_doubled_branch"
OUT = ROOT / "analysis/paper123_figs"
EPS = 0.3


def main():
    dense = json.loads((B / "dense_sign1_tol2e-12/results.json").read_text())
    kc = json.loads((B / "confirmed_sign1_tol2e-12/critical.json").read_text())["K"]
    pts = json.loads((ROOT / "analysis/three_flip_scaling/points.json").read_text())[:8]
    assert len(dense) == 20 and all(r["K"] < kc for r in dense)
    fig = plt.figure(figsize=(7.0, 2.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.42)
    a = fig.add_subplot(gs[0])
    left = min(r["K"] for r in dense) - 0.0005
    a.plot([EPS * left, EPS * kc], [0, 0], color="#2370cd", lw=1.8, label="parent: stable")
    a.plot([EPS * kc, EPS * -0.180], [0, 0], color="#2370cd", ls="--", lw=1.8, label="parent: unstable")
    a.scatter([EPS * r["K"] for r in dense], [r["amplitude_coordinate"] for r in dense], facecolors="none",
              edgecolors="#c85014", s=18, lw=1.0, label="doubled orbit (saddle)")
    a.axvline(EPS * kc, color="0.5", ls=":", lw=0.9)
    a.set_xlabel(r"$\varepsilon K$", fontsize=9)
    a.set_ylabel(r"auxiliary coordinate $a$", fontsize=9)
    a.set_title("(a)", fontsize=9, loc="left")
    a.legend(fontsize=6.5, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.07))
    x = EPS * np.array([r["deltaK"] for r in pts])
    y = np.array([r["mean_distance"] for r in pts])
    b = fig.add_subplot(gs[1])
    b.loglog(x, y, "o", ms=3.5, color="#2370cd", label="$D$")
    b.loglog(x, (y[0] / np.sqrt(x[0])) * np.sqrt(x), "--", color="#c85014", lw=1, label=r"$\propto\Delta^{1/2}$")
    b.set_xlabel(r"$\Delta=\varepsilon(K_{\rm PD}-K)$", fontsize=9)
    b.set_ylabel("section distance $D$", fontsize=9)
    b.set_title("(b)", fontsize=9, loc="left")
    b.legend(fontsize=7, frameon=False, loc="upper left")
    c = fig.add_subplot(gs[2])
    c.semilogx(x, [r["multiplier_ratio"] for r in pts], "o", ms=3.5, color="#2370cd")
    c.axhline(1, color="0.5", ls="--", lw=0.9)
    c.set_xlabel(r"$\Delta=\varepsilon(K_{\rm PD}-K)$", fontsize=9)
    c.set_ylabel(r"$(\mu_s-1)/[4(1+\mu_p)]$", fontsize=9)
    c.set_title("(c)", fontsize=9, loc="left")
    for ax in (a, b, c):
        ax.tick_params(labelsize=7.5)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_saddle_pd.{ext}", dpi=200, bbox_inches="tight")
    fit = np.polyfit(np.log(x[:4]), np.log(y[:4]), 1)[0]
    print("eps*K_PD", EPS * kc, "exponent (4 nearest)", round(fit, 5))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Uncoupled element in the gray region of SI Fig. S1 (three equilibria; 2026-11-05, author's request "1.で確認して，
自励振動であればその旨を明記してください"). x' = (x - x^3/3 - y)/eps, y' = eps (x + beta - gamma y).

Grid: the points of a (beta, gamma) lattice (step 0.02 in beta, 0.05 in gamma, gamma <= 1.4) inside the gray region,
eps = 0.2, 0.3, 0.4, 1, 2. Twenty initial points uniform in [-3, 3] x [-2.5, 2.5] (seed 1) and, for each
equilibrium, two points 1e-3 off it. LSODA (rtol 1e-9, atol 1e-11) to t = 4000 / min(eps, 1) (times eps for eps > 1);
the last quarter decides: rest (within 1e-6 of an equilibrium, which one), or a periodic oscillation (amplitude in x,
period from upward crossings of x = 0 (interpolated), spread of the periods < 1e-3).
  -> analysis/excitable_region/gray_region_waveforms.json, gray_region_waveforms.{pdf,png} (examples)
"""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/excitable_region"


def roots(b, g):
    r = np.roots([-1 / 3, 0, 1 - 1 / g, -b / g])
    return np.sort(r[abs(r.imag) < 1e-9].real)


def run(z0, e, b, g, T):
    f = lambda t, z: [(z[0] - z[0] ** 3 / 3 - z[1]) / e, e * (z[0] + b - g * z[1])]
    return solve_ivp(f, (0, T), z0, method="LSODA", rtol=1e-9, atol=1e-11, dense_output=True)


def classify(s, eqs, b, g, T):
    t = np.linspace(.75 * T, T, 400001)
    z = s.sol(t)
    for i, x in enumerate(eqs):
        if np.max(abs(z[0] - x)) < 1e-6 and np.max(abs(z[1] - (x + b) / g)) < 1e-6:
            return dict(kind="rest", which=["left", "middle", "right"][i])
    i = np.where((z[0][:-1] < 0) & (z[0][1:] >= 0))[0]
    # crossing times interpolated linearly (the sampled times alone were too coarse for the 1e-3 test; fixed 2026-11-05)
    up = t[i] - z[0][i] * (t[i + 1] - t[i]) / (z[0][i + 1] - z[0][i])
    if len(up) < 4:
        return dict(kind="other", amp=float(np.ptp(z[0])))
    per = np.diff(up)
    return dict(kind="periodic" if per.std() / per.mean() < 1e-3 else "other", period=float(per.mean()),
                xmin=float(z[0].min()), xmax=float(z[0].max()))


def main():
    rng = np.random.default_rng(1)
    ics = np.c_[rng.uniform(-3, 3, 20), rng.uniform(-2.5, 2.5, 20)]
    pts = [(round(b, 2), round(g, 2)) for g in np.arange(1.05, 1.4001, .05) for b in np.arange(0, .3001, .02)
           if len(roots(b, g)) == 3]
    rows = []
    for b, g in pts:
        eqs = roots(b, g)
        for e in (0.2, 0.3, 0.4, 1., 2.):
            T = 4000 / min(e, 1) * max(e, 1)
            starts = list(ics) + [np.array([x + d, (x + b) / g]) for x in eqs for d in (1e-3, -1e-3)]
            res = [classify(run(z0, e, b, g, T), eqs, b, g, T) for z0 in starts]
            kinds = sorted({r["kind"] + (":" + r["which"] if r["kind"] == "rest" else "") for r in res})
            per = [r for r in res if r["kind"] == "periodic"]
            rows.append(dict(beta=b, gamma=g, eps=e, equilibria=eqs.tolist(), outcomes=kinds,
                             n_periodic=len(per), n_rest=sum(r["kind"] == "rest" for r in res), n_starts=len(res),
                             period=float(np.median([r["period"] for r in per])) if per else None,
                             x_range=[min(r["xmin"] for r in per), max(r["xmax"] for r in per)] if per else None))
            print(b, g, e, kinds, rows[-1]["period"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gray_region_waveforms.json").write_text(json.dumps(rows, indent=1))
    # examples: one point, three eps
    b, g = 0.05, 1.3
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3))
    xx = np.linspace(-2.3, 2.3, 400)
    ax[1].plot(xx, xx - xx ** 3 / 3, color="0.6", lw=.8); ax[1].plot(xx, (xx + b) / g, color="0.6", lw=.8)
    for e, c in ((0.3, "#2b5d7d"), (1., "#b2182b"), (2., "#4d9221")):
        T = 4000 / min(e, 1) * max(e, 1)
        s = run([0.5, 0.], e, b, g, T)
        t = np.linspace(T - 60, T, 3000); z = s.sol(t)
        ax[0].plot(t - t[0], z[0], color=c, lw=1, label=rf"$\varepsilon={e:g}$")
        ax[1].plot(z[0], z[1], color=c, lw=1)
    for x in roots(b, g):
        ax[1].plot(x, (x + b) / g, "ko", ms=3)
    ax[0].set_xlabel("t"); ax[0].set_ylabel("x"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("x"); ax[1].set_ylabel("y"); ax[1].set_ylim(-1.5, 1.5)
    fig.suptitle(rf"uncoupled element, $(\beta,\gamma)=({b},{g})$", fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"gray_region_waveforms.{ext}", dpi=200)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Third harmonic of the waveform versus internal multipliers along the x:y:y three-cluster family (exploratory).

Question (docs/RESULTS_NOTES.md, 2026-10-22): at K = -3 the 34:33:33 orbit has almost no third harmonic in its element
waveform (1.2% of the first), an almost constant mean field, and the weakest internal contraction of the four
coexisting orbits of Fig. 1. In a balanced m-cluster state the time-varying part of x_bar consists only of harmonics of
order m, 2m, ... of the element waveform (the analogue of Okuda's condition). Within the family x:y:y
(y = (100 - x)/2), does the internal multiplier follow the size of the third harmonic / of the x_bar fluctuation?

From analysis/three_cluster_stability/independent/C_K-3.npz (34:33:33, K = -3, eps = 0.3) the orbit is carried in K
(at 34:33:33) to each value in --Ks, then the populations are changed continuously to x:y:y (population step 0.25),
shooting at each step (tolerance 2e-11). Each final orbit is audited (eps_three_cluster.Partition.audit) and its
waveforms are re-integrated on 2^14 uniform samples (DOP853, rtol 1e-12). The firing order (first upward x = 0
crossing) gives the fraction p_pred of the cluster firing just before each cluster.

  python3 scripts/xyy_harmonics.py [--Ks -3,-1.6666666667] [--xs 20:51:2]      (light; runs locally)
  Output: analysis/waveform_harmonics/xyy.json
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eps_three_cluster import Partition, ROOT  # noqa: E402

E, TOL, M = .3, 2e-11, 2 ** 14
SRC = ROOT / "analysis/three_cluster_stability/independent/C_K-3.npz"
OUT = ROOT / "analysis/waveform_harmonics"


def carry_K(w, K0, K1, sizes):
    part = Partition(sizes)
    for K in np.linspace(K0, K1, max(2, int(abs(K1 - K0) / .05) + 1))[1:]:
        w = part.shoot(w, K, E, TOL)
        if w is None:
            raise RuntimeError(f"K continuation failed at {K}")
    return w


def carry_pop(w, K, x0, x1):
    out = []
    for x in np.arange(x0, x1 + np.sign(x1 - x0) * .125, np.sign(x1 - x0) * .25)[1:]:
        w = Partition([x, (100 - x) / 2, (100 - x) / 2]).shoot(w, K, E, TOL)
        if w is None:
            break
        out.append((float(x), w))
    return out


def harmonics(sizes, w, K):
    part = Partition(sizes)
    T, m = w[-1], part.m
    s = solve_ivp(lambda _t, v: part.rhs(v, K, E), (0, T), w[:-1], method="DOP853", rtol=1e-12, atol=1e-14,
                  t_eval=np.linspace(0, T, M + 1), max_step=.01)
    x = s.y[:m, :-1]
    xb = part.p @ x
    c = np.abs(np.fft.rfft(x, axis=1)) / M * 2
    cb = np.abs(np.fft.rfft(xb)) / M * 2
    up = [float(np.flatnonzero((np.roll(xa, 1) < 0) & (xa >= 0))[0]) / M * T for xa in x]  # upward x = 0 (cyclic)
    order = [int(i) for i in np.argsort(up)]
    pred = {order[i]: order[i - 1] for i in range(m)}  # cluster firing just before each cluster
    return dict(rel_c3=(c[:, 3] / c[:, 1]).tolist(), rel_c6=(c[:, 6] / c[:, 1]).tolist(),
                xbar_std=float(xb.std()), xbar_c=[float(v) for v in cb[1:7]], firing_order=order,
                p_pred=[float(part.p[pred[a]]) for a in range(m)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ks", default="-3,-1.6666666667")
    ap.add_argument("--xs", default="20:51:2")
    a = ap.parse_args()
    lo, hi, st = (int(v) for v in a.xs.split(":"))
    xs = set(range(lo, hi, st)) | {34}
    d = np.load(SRC)
    w0 = d["w"]
    rows = []
    for K in (float(v) for v in a.Ks.split(",")):
        wK = carry_K(w0.copy(), -3., K, [34, 33, 33]) if K != -3 else w0.copy()
        track = [(34., wK)] + carry_pop(wK, K, 34, min(xs)) + carry_pop(wK, K, 34, max(xs))
        for x, w in sorted(track):
            if not any(abs(x - v) < 1e-9 for v in xs):
                continue
            sizes = [x, (100 - x) / 2, (100 - x) / 2]
            au = Partition(sizes).audit(w, K, E, TOL)
            h = harmonics(sizes, w, K)
            row = dict(K=K, q=E * K, x=x, period=float(w[-1]), valid=au["valid"], stable=au["stable"],
                       collective_max=au["collective_max"], internal_max=au["internal_max"], **h)
            rows.append(row)
            print(f"K={K:.3f} x={x:4.1f} T={w[-1]:.3f} valid={au['valid']} coll={au['collective_max']:.3f} "
                  f"internal(x,y,y)={np.round(au['internal_max'], 3).tolist()}  c3/c1(x,y,y)="
                  f"{np.round(h['rel_c3'], 3).tolist()}  xbar std={h['xbar_std']:.3f} "
                  f"|xbar_k| k=1..3={np.round(h['xbar_c'][:3], 3).tolist()}  order={h['firing_order']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "xyy.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""How far are the paper-1 periodic cluster orbits from (clustered) splay states? (exploratory, 2026-10-24)

A clustered splay state of n equal clusters fires at equal time intervals T/n and each cluster follows the same
waveform shifted by T/n (Ronge & Zaks, Eur. Phys. J. Spec. Top. 230, 2717 (2021)). For each orbit (eps = 0.3; the
branches of main-text Tables I and II), with p_k the population fractions and t_k the upward x_k = 0 crossing of cluster
k within one period (event location, DOP853 rtol 1e-12), sorted in firing order:
  imbalance  max_k |p_k - 1/n|
  delta      max_k |Delta_k / T - 1/n|, Delta_k = t_{k+1} - t_k (cyclic)
  cv         std(Delta_k) / mean(Delta_k)
  R_q        |sum_k p_k exp(i q 2 pi t_k / T)|, q = 1..n (Daido-type order parameters of the firing phases; a perfect
             (n, N/n) splay gives R_1 = ... = R_{n-1} = 0 and R_n = 1)
  waveform   max over consecutive clusters and over one period of |X_{k+1}(t + t_{k+1}) - X_k(t + t_k)| (x and y),
             divided by the x range of the orbit: difference of the waveforms after aligning each at its own firing
Orbits: shot at the stated K from saved states (analysis/three_cluster_stability point000 for branches A, B, C;
analysis/baseline_K_continuation seed1001/seed1004 at K = -3.05 for the five- and seven-cluster orbits; random
centroids for 50:50), continued in K by shooting where needed. -> analysis/splay_indices.json
"""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eps_three_cluster import Partition, ROOT  # noqa: E402

E = .3
TOL = 2e-12
A = ROOT / "analysis"


def continue_to(part, w, K0, K1, steps=5):
    for K in np.linspace(K0, K1, steps + 1)[1:]:
        w2 = part.shoot(w, K, E, TOL)
        if w2 is None:
            raise RuntimeError(f"shooting failed at K={K}")
        w = w2
    return w


def from_random(sizes, K, Tref, seeds=range(1, 40)):
    part = Partition(sizes)
    m = len(sizes)
    for s in seeds:
        rng = np.random.default_rng(s)
        v = np.r_[rng.uniform(-2, 2, m), rng.uniform(-.6, 1.4, m)]
        sol = solve_ivp(lambda _t, u: part.rhs(u, K, E), (0, 4000), v, method="DOP853", rtol=1e-10, atol=1e-12,
                        max_step=.05, events=lambda _t, u: u[0])
        ev = [y for t, y in zip(sol.t_events[0], sol.y_events[0]) if part.rhs(y, K, E)[0] > 0]
        if len(ev) < 3:
            continue
        T0 = np.diff([t for t, y in zip(sol.t_events[0], sol.y_events[0]) if part.rhs(y, K, E)[0] > 0])[-1]
        w = part.shoot(np.r_[ev[-1], T0], K, E, TOL)
        if w is not None and abs(w[-1] - Tref) < 1e-5:
            return part, w
    raise RuntimeError("orbit not found")


def indices(part, w, K):
    m, n = part.m, part.n
    T = w[-1]
    evs = []
    for k in range(m):
        def ev(_t, u, k=k):
            return u[k]
        ev.direction = 1
        evs.append(ev)
    s = solve_ivp(lambda _t, u: part.rhs(u, K, E), (0, 2 * T), w[:n], method="DOP853", rtol=TOL, atol=TOL * .01,
                  max_step=.02, events=evs, dense_output=True)
    # first upward crossing of each cluster after t = 0 (the phase condition x_1 = 0 at t = 0 need not be upward)
    t = np.array([s.t_events[k][s.t_events[k] > 1e-9][0] % T for k in range(m)])
    t[t > T - 1e-7] = 0.0
    order = np.argsort(t)
    tk, p = t[order], (part.sizes / part.sizes.sum())[order]
    D = np.diff(np.r_[tk, tk[0] + T])
    R = [float(abs(np.sum(p * np.exp(1j * q * 2 * np.pi * tk / T)))) for q in range(1, m + 1)]
    tt = np.linspace(0, T, 4001)
    X = [s.sol(tt + tk[j])[[order[j], order[j] + m]] for j in range(m)]
    xr = np.ptp(s.sol(tt)[:m])
    wf = max(np.max(abs(X[(j + 1) % m] - X[j])) for j in range(m)) / xr
    return dict(K=K, period=float(T), sizes_firing_order=part.sizes[order].tolist(),
                imbalance=float(np.max(abs(part.sizes / part.sizes.sum() - 1 / m))),
                intervals_over_T=(D / T).tolist(), delta=float(np.max(abs(D / T - 1 / m))),
                cv=float(D.std() / D.mean()), R=R, waveform=float(wf))


def main():
    out = {}
    # two clusters 50:50
    part, w = from_random([50, 50], -3., 12.41398603)
    out["2 (50:50), K=-3"] = indices(part, w, -3.)
    # three-cluster branches
    for name, K0, K in [("A", -2., -2.), ("B", -6.5, -6.5), ("C", -2., -3.)]:
        f = np.load(A / f"three_cluster_stability/{name}_dir1_tol2e-12_step{'0.025_kmax0' if name == 'C' else '0.05' + ('_kmax0' if name == 'A' else '')}/point000.npz")
        part = Partition(f["sizes"].tolist())
        w = part.shoot(f["w"], K0, E, TOL)
        if K != K0:
            w = continue_to(part, w, K0, K)
        out[f"3{name} ({':'.join(map(str, f['sizes']))}), K={K:g}"] = indices(part, w, K)
    # five and seven clusters from the baseline continuation at K = -3.05
    res = json.loads((A / "baseline_K_continuation/results.json").read_text())
    for seed in (1001, 1004):
        r = [x for x in res if x.get("seed") == seed and "sizes" in x][0]
        f = np.load(A / f"baseline_K_continuation/seed{seed}_K-3.05_tol1e-11.npz")
        part = Partition(r["sizes"])
        w = part.shoot(np.r_[f["start"], f["period"]], -3.05, E, TOL)
        w = continue_to(part, w, -3.05, -3., 2)
        out[f"{len(r['sizes'])} ({':'.join(map(str, r['sizes']))}), K=-3"] = indices(part, w, -3.)
    for k, v in out.items():
        print(f"{k:40s} T {v['period']:.8f} imbalance {v['imbalance']:.3f} delta {v['delta']:.4f} cv {v['cv']:.4f}"
              f" R {np.round(v['R'], 4).tolist()} waveform {v['waveform']:.4f}")
        print(f"{'':40s} firing order sizes {v['sizes_firing_order']} intervals/T {np.round(v['intervals_over_T'], 4).tolist()}")
    (A / "splay_indices.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

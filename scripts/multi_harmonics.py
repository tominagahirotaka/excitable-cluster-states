#!/usr/bin/env python3
"""m-th harmonic of the waveform versus internal multipliers for five- and seven-cluster orbits (exploratory).

Question (docs/RESULTS_NOTES.md, 2026-10-22): along the x:y:y three-cluster family the internal multiplier of a cluster
follows the fraction p_pred of the cluster firing just before it, not the third harmonic of the waveform. Is it the same
for five- and seven-cluster orbits (harmonic of order m)?

From the five- or seven-cluster orbit of Fig. 1 (manuscript/figures/orbit_seed1001.npz, 19:25:17:23:16;
orbit_seed1004.npz, 12:13:13:19:17:15:11; K = -3, eps = 0.3) the orbit is carried in K to --K (at the original
populations) and then the fractions are changed linearly to a random target p0 * exp(sigma g) (normalized; g standard
normal from seed --target), shooting at each step of the homotopy (tolerance 2e-11; step halved on failure). Orbits at
s = 0.25, 0.5, 0.75, 1 of the homotopy are audited (eps_three_cluster.Partition.audit) and their waveforms are
re-integrated on 2^14 uniform samples; upward and downward x = 0 crossing times of each cluster are
saved. Target 0 is the original partition.

  python3 scripts/multi_harmonics.py --m 5 --K -3 --target 3      (remote host: scipy)
  Output: analysis/waveform_harmonics/multi/m<m>_K<K>_t<target>.json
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
SRC = {5: ROOT / "manuscript/figures/orbit_seed1001.npz", 7: ROOT / "manuscript/figures/orbit_seed1004.npz"}
OUT = ROOT / "analysis/waveform_harmonics/multi"


def measure(p, w, K):
    part = Partition(p)
    m, T = part.m, w[-1]
    s = solve_ivp(lambda _t, v: part.rhs(v, K, E), (0, T), w[:-1], method="DOP853", rtol=1e-12, atol=1e-14,
                  t_eval=np.linspace(0, T, M + 1), max_step=.01)
    x = s.y[:m, :-1]
    xb = part.p @ x
    c = np.abs(np.fft.rfft(x, axis=1)) / M * 2
    up = [float(np.flatnonzero((np.roll(xa, 1) < 0) & (xa >= 0))[0]) / M * T for xa in x]
    down = [float(np.flatnonzero((np.roll(xa, 1) >= 0) & (xa < 0))[0]) / M * T for xa in x]
    order = [int(i) for i in np.argsort(up)]
    pred = {order[i]: order[i - 1] for i in range(m)}
    au = part.audit(w, K, E, TOL)
    return dict(fractions=part.p.tolist(), period=float(T), valid=au["valid"], stable=au["stable"],
                collective_max=au["collective_max"], internal_max=au["internal_max"],
                rel_cm=(c[:, m] / c[:, 1]).tolist(), xbar_std=float(xb.std()), firing_order=order,
                p_pred=[float(part.p[pred[a]]) for a in range(m)], t_up=up, t_down=down)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, choices=[5, 7], default=5)
    ap.add_argument("--K", type=float, default=-3.)
    ap.add_argument("--target", type=int, default=0)
    ap.add_argument("--sigma", type=float, default=.35)
    a = ap.parse_args()
    d = np.load(SRC[a.m])
    p0 = d["sizes"] / d["sizes"].sum()
    w = Partition(p0).shoot(np.r_[d["z"][:, 0], d["t"][-1] - d["t"][0]], -3., E, TOL)
    assert w is not None
    for K in np.linspace(-3., a.K, max(2, int(abs(a.K + 3) / .05) + 1))[1:]:
        w = Partition(p0).shoot(w, K, E, TOL)
        if w is None:
            raise SystemExit(f"K continuation failed at {K}")
    g = np.random.default_rng(a.target).standard_normal(a.m)
    p1 = p0 * np.exp(a.sigma * g) if a.target else p0
    p1 /= p1.sum()
    rows, s, ds = [], 0., .05
    marks = [.25, .5, .75, 1.] if a.target else [1.]
    if not a.target:
        rows.append(dict(s=1., **measure(p0, w, a.K)))
    while a.target and s < 1 - 1e-12 and ds > 1e-3:
        s1 = min(1., s + ds)
        nxt = Partition((1 - s1) * p0 + s1 * p1).shoot(w, a.K, E, TOL)
        if nxt is None:
            ds /= 2
            continue
        w, s = nxt, s1
        ds = min(.05, ds * 1.5)
        if any(abs(s - mk) < 1e-9 for mk in marks):
            rows.append(dict(s=s, **measure((1 - s) * p0 + s * p1, w, a.K)))
    if a.target and not rows or (rows and rows[-1]["s"] < s - 1e-9):
        rows.append(dict(s=s, **measure((1 - s) * p0 + s * p1, w, a.K)))  # furthest point reached
    for r in rows:
        print(f"m={a.m} K={a.K} t={a.target} s={r['s']:.3f} valid={r['valid']} coll={r['collective_max']:.3f} "
              f"mu={np.round(r['internal_max'], 3).tolist()} p_pred={np.round(r['p_pred'], 3).tolist()} "
              f"cm/c1={np.round(r['rel_cm'], 3).tolist()}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"m{a.m}_K{a.K:g}_t{a.target}.json").write_text(json.dumps(dict(m=a.m, K=a.K, target=a.target,
                                                                          sigma=a.sigma, rows=rows), indent=1))


if __name__ == "__main__":
    main()

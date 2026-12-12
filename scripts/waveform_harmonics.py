#!/usr/bin/env python3
"""Harmonic content of the activator waveform of the four coexisting orbits of Fig. 1 (K = -3, N = 100; exploratory).

Question (docs/RESULTS_NOTES.md, 2026-10-22): for phase oscillators, a balanced m-cluster state can be asymptotically
stable within clusters only if the phase coupling function has harmonics of order m or its multiples (Okuda 1993).
With coupling through x, the k-th harmonic of that function is roughly the product of the k-th harmonics of the phase
sensitivity and of the waveform x. Does the harmonic order of the waveform bound the cluster count of the orbits here?

Each orbit is re-integrated over one period from its saved state (reduced cluster equations, DOP853, rtol 1e-12) on
2^14 uniform samples. For each cluster waveform X_a(t) and for the mean field x_bar(t) the Fourier amplitudes |c_k|
(k = harmonic of the orbit period) are reported relative to the largest nonzero harmonic.

  python3 scripts/waveform_harmonics.py      (light; runs locally)
  Output: analysis/waveform_harmonics/harmonics.json
"""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eps_three_cluster import Partition, ROOT  # noqa: E402

E, K, M = .3, -3., 2 ** 14
SPEC = [("analysis/equal_two_cluster/confirmed_orbit_K-3_tol2e-12.npz", [50, 50]),
        ("analysis/three_cluster_stability/independent/C_K-3.npz", [34, 33, 33]),
        ("manuscript/figures/orbit_seed1001.npz", [19, 25, 17, 23, 16]),
        ("manuscript/figures/orbit_seed1004.npz", [12, 13, 13, 19, 17, 15, 11])]
OUT = ROOT / "analysis/waveform_harmonics"


def amplitudes(u):
    c = np.abs(np.fft.rfft(u)) / len(u)
    return c[1:]  # c[k-1] is harmonic k


def last_above(r, thr):
    k = np.flatnonzero(r > thr)
    return int(k[-1] + 1) if len(k) else 0


def main():
    rows = []
    for path, sizes in SPEC:
        d = np.load(ROOT / path)
        T, z0 = float(d["t"][-1] - d["t"][0]), d["z"][:, 0]
        part = Partition(sizes)
        t = np.linspace(0, T, M + 1)
        s = solve_ivp(lambda _t, v: part.rhs(v, K, E), (0, T), z0, method="DOP853", rtol=1e-12, atol=1e-14,
                      t_eval=t, max_step=.01)
        z = s.y
        m = len(sizes)
        ret = float(np.max(np.abs(z[:, -1] - z[:, 0])))
        x = z[:m, :-1]
        xbar = part.p @ x
        ce = np.array([amplitudes(xa) for xa in x])
        r = ce / ce.max(axis=1, keepdims=True)
        cm = amplitudes(xbar)
        rm = cm / cm.max()
        row = dict(source=path, sizes=sizes, m=m, period=T, return_error=ret,
                   element=dict(
                       last_harmonic_above={str(th): max(last_above(ra, th) for ra in r) for th in (1e-1, 1e-2, 1e-3)},
                       rel_amplitude_k1_to_20=np.round(r.mean(0)[:20], 5).tolist(),
                       rel_amplitude_at_m_2m=[float(r.mean(0)[m - 1]), float(r.mean(0)[2 * m - 1])],
                       power_fraction_up_to_k={str(k): float((ce[:, :k] ** 2).sum() / (ce ** 2).sum())
                                               for k in (1, 2, 3, 5, 7, 10)}),
                   mean_field=dict(
                       largest_harmonics=[int(k + 1) for k in np.argsort(-cm)[:4]],
                       rel_amplitude_k1_to_21=np.round(rm[:21], 5).tolist()))
        rows.append(row)
        e = row["element"]
        print(f"m={m} T={T:.3f} ret={ret:.1e}  element: last k above 1e-1/1e-2/1e-3 = "
              f"{list(e['last_harmonic_above'].values())}  |c_m|,|c_2m| rel = "
              f"{e['rel_amplitude_at_m_2m'][0]:.3f}, {e['rel_amplitude_at_m_2m'][1]:.3f}  "
              f"power<=k(1,2,3,5,7,10) = {[round(v, 3) for v in e['power_fraction_up_to_k'].values()]}")
        print(f"      element rel |c_k| k=1..12: {np.round(r.mean(0)[:12], 3).tolist()}")
        print(f"      mean field largest harmonics {row['mean_field']['largest_harmonics']}; "
              f"rel |c_k| k=1..12: {np.round(rm[:12], 3).tolist()}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "harmonics.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

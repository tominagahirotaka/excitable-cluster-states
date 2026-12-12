#!/usr/bin/env python3
"""What are the final states for which no periodic orbit was found (many_cluster_check, status no_recurrence)?
(exploratory, 2026-10-22)

For the unflagged runs of analysis/many_cluster_check/summary.json with audit "no_recurrence" (4 runs), the reduced
m-cluster system (eps_three_cluster.Partition) is integrated from the cluster centroids of the saved final state:
  1. transient to t = --transient (DOP853, rtol 1e-10, atol 1e-12, max step 0.05);
  2. then --length time units with the variational equations of the reduced system (QR renormalization every 5
     time units -> Lyapunov spectrum of the 2m-dimensional reduced system) and of the internal 2x2 block of every
     cluster, d(dx, dy)/dt = [[(1 - x_a^2)/eps - K, -1/eps], [eps, -eps gamma]] (dx, dy) (largest transverse
     exponent of cluster a);
  3. upward section x_1 = 0: return times and states; for lags 1..400 the smallest return distance
     max|z_k - z_{k-lag}| over the last 200 returns (a longer period would give a small value).
Running estimates of the exponents are saved at a quarter, half and all of --length.

  python3 scripts/no_recurrence_check.py --index 64        (remote host: scipy)
  Output: analysis/many_cluster_check/norec_<index>.json
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eps_three_cluster import Partition, ROOT, GAMMA  # noqa: E402

OUT = ROOT / "analysis/many_cluster_check"
OPT = dict(method="DOP853", rtol=1e-10, atol=1e-12, max_step=.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--transient", type=float, default=2000.)
    ap.add_argument("--length", type=float, default=40000.)
    a = ap.parse_args()
    r = json.loads((OUT / "selected.json").read_text())[a.index]
    e, K = r["eps"], r["K"]
    z = np.asarray(r["final_state"], float)
    N = z.size // 2
    d = np.maximum(abs(z[:N, None] - z[None, :N]), abs(z[N:, None] - z[None, N:]))
    m, lab = connected_components(d < 1e-4, directed=False)
    sizes = np.bincount(lab)
    part = Partition(sizes)
    n = 2 * m
    v = np.r_[[z[:N][lab == c].mean() for c in range(m)], [z[N:][lab == c].mean() for c in range(m)]]
    v = solve_ivp(lambda _t, u: part.rhs(u, K, e), (0, a.transient), v, **OPT).y[:, -1]

    def f(_t, u):
        s = u[:n]
        Q = u[n:n + n * n].reshape(n, n)
        W = u[n + n * n:].reshape(m, 2, 2)
        Ji = np.zeros((m, 2, 2))
        Ji[:, 0, 0] = (1 - s[:m] ** 2) / e - K
        Ji[:, 0, 1] = -1 / e
        Ji[:, 1, 0] = e
        Ji[:, 1, 1] = -e * GAMMA
        return np.r_[part.rhs(s, K, e), (part.jac(s, K, e) @ Q).ravel(), np.einsum("aij,ajk->aik", Ji, W).ravel()]

    def sec(_t, u):
        return u[0]
    sec.direction = 1
    Q, W = np.eye(n), np.tile(np.eye(2), (m, 1, 1))
    lsum, isum = np.zeros(n), np.zeros(m)
    tr, xs, t, dt = [], [], 0., 5.
    marks, est = {a.length / 4, a.length / 2, a.length}, []
    while t < a.length - 1e-9:
        s = solve_ivp(f, (t, t + dt), np.r_[v, Q.ravel(), W.ravel()], events=sec, **OPT)
        tr += s.t_events[0].tolist()
        xs += [y[:n].tolist() for y in s.y_events[0]]
        u = s.y[:, -1]
        v = u[:n]
        Q, R = np.linalg.qr(u[n:n + n * n].reshape(n, n))
        lsum += np.log(abs(np.diag(R)))
        W = u[n + n * n:].reshape(m, 2, 2)
        for c in range(m):
            q, rr = np.linalg.qr(W[c])
            isum[c] += np.log(abs(rr[0, 0]))  # first column: growth of a generic vector -> largest exponent
            W[c] = q
        t += dt
        if any(abs(t - mk) < 1e-6 for mk in marks):
            est.append(dict(t=t, lyap=(lsum / t).tolist(), internal=(isum / t).tolist()))
    X = np.asarray(xs)
    w = min(200, len(X) // 3)
    tail = X[-w:]
    lagd = [float(min(np.max(abs(X[k] - X[k - L])) for k in range(len(X) - w, len(X)))) for L in range(1, 401)
            if len(X) > L + w]
    ret = np.diff(tr)
    res = dict(index=a.index, N=r["N"], eps=e, K=K, epsK=round(e * K, 3), seed=r["seed"], sizes=sizes.tolist(),
               transient=a.transient, length=a.length, estimates=est, returns=len(tr),
               return_time_mean=float(ret.mean()), return_time_std=float(ret.std()),
               return_time_min=float(ret.min()), return_time_max=float(ret.max()),
               best_lag=int(np.argmin(lagd)) + 1, best_lag_distance=float(min(lagd)), lag_distance=lagd,
               section_tail=tail.tolist(), section_spread=np.ptp(tail, axis=0).tolist())
    (OUT / f"norec_{a.index:04d}.json").write_text(json.dumps(res))
    fin = est[-1]
    print(a.index, r["N"], e, round(e * K, 2), r["seed"], sizes.tolist(),
          "lyap", np.round(sorted(fin["lyap"], reverse=True)[:4], 5).tolist(),
          "internal", np.round(fin["internal"], 4).tolist(),
          "returns", len(tr), "T mean/std", round(ret.mean(), 3), round(ret.std(), 4),
          "best lag", res["best_lag"], f"{res['best_lag_distance']:.2e}", flush=True)


if __name__ == "__main__":
    main()

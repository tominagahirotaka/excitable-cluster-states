#!/usr/bin/env python3
"""Where along the period does the firing lag of a split volley contract? (exploratory, 2026-10-24)

For each example of scripts/split_volley_check.py (two clusters a, b that fire almost together):
  - monodromy of the split orbit (Partition.flow); among the non-neutral Floquet vectors, the one whose component
    along the pair difference (x_a - x_b, y_a - y_b) is largest relative to its norm; its multiplier mu;
  - the orbit and a copy displaced by 1e-7 along that vector are integrated over four periods with events, for each
    of the two clusters, at x = -1 upward (start of the up-jump), x = 1.5 upward (end of the up-jump), x = 1
    downward (start of the down-jump) and x = -1.5 downward (end of the down-jump);
  - at every event the lag t_a - t_b is formed; the change of the lag deviation (copy minus orbit) over each
    segment gives a contraction factor: up-jump (A->B), right branch (B->C), down-jump (C->D), left branch (D->A).
    The product over one cycle should reproduce mu when the lag represents the mode.
  - segment transfer (more robust when the Floquet vector is superstable): at the start of each segment, the
    smaller cluster is advanced by delta = 1e-6 along its own motion; the remaining lag shift at the end of the
    segment divided by delta (1: passes unchanged, 0: erased, > 1: amplified).
-> analysis/firing_gaps/split_volley_floquet.json
"""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eps_three_cluster import Partition, ROOT  # noqa: E402
import firing_gaps_census as fg  # noqa: E402
import split_volley_check as sv  # noqa: E402

LEVELS = [(-1.0, 1, "A up-jump start"), (1.5, 1, "B up-jump end"), (1.0, -1, "C down-jump start"),
          (-1.5, -1, "D down-jump end")]


def events_for(m, clusters):
    evs = []
    for c in clusters:
        for lev, d, _ in LEVELS:
            def ev(_t, u, c=c, lev=lev):
                return u[c] - lev
            ev.direction = d
            evs.append(ev)
    return evs


def first_event(part, z, K, e, c, j, tmax):
    lev, d, _ = LEVELS[j]
    def ev(_t, u):
        return u[c] - lev
    ev.direction = d
    ev.terminal = True
    s = solve_ivp(lambda _t, u: part.rhs(u, K, e), (0, tmax), z, method="DOP853", rtol=1e-12, atol=1e-14,
                  max_step=.01, events=ev)
    return s.t_events[0][0], s.y_events[0][0]


def segment_factors(part, w, K, e, sm, lg, delta=1e-6):
    """Timing shift delta of the smaller cluster at the start of each segment (its own event j); remaining shift of
    the lag at the end of the segment (event j+1 of both clusters). Factor 1: the shift passes unchanged; 0: erased."""
    m, n = part.m, part.n
    T = w[-1]
    out = {}
    for j in range(len(LEVELS)):
        t0, z = first_event(part, w[:n], K, e, sm, j, 3 * T)
        z1 = z.copy()
        f = part.rhs(z, K, e)
        z1[sm] += delta * f[sm]          # advance cluster sm by delta along its own motion
        z1[sm + m] += delta * f[sm + m]
        jn = (j + 1) % len(LEVELS)
        lags = []
        for zz in (z, z1):
            ta, _ = first_event(part, zz, K, e, sm, jn, 2 * T)
            # event of the other cluster nearest in time
            evs = events_for(m, (lg,))[jn:jn + 1]
            s = solve_ivp(lambda _t, u: part.rhs(u, K, e), (0, 2 * T), zz, method="DOP853", rtol=1e-12, atol=1e-14,
                          max_step=.01, events=evs)
            tb = s.t_events[0]
            lags.append(ta - tb[np.argmin(abs(tb - ta))])
        out[f"{LEVELS[j][2][0]}->{LEVELS[jn][2][0]}"] = float((lags[1] - lags[0]) / (-delta))
    out["cycle"] = float(np.prod([v for v in out.values()]))
    return out


def run(part, z, K, e, T, evs):
    s = solve_ivp(lambda _t, u: part.rhs(u, K, e), (0, 4 * T), z, method="DOP853", rtol=1e-12, atol=1e-14,
                  max_step=.01, events=evs)
    return s.t_events


def analyse(part, w, K, e, label):
    m, n = part.m, part.n
    T = w[-1]
    sm, lg, gap, _ = sv.pair_of_volley(part, w, K, e)
    _, A = part.flow(w, K, e, sv.TOL)
    M = A[:n, :n] + np.eye(n)
    mu, V = np.linalg.eig(M)
    g = part.rhs(w[:n], K, e)
    best, score = None, -1
    for i in range(n):
        if abs(mu[i] - 1) < 1e-6:
            continue  # neutral (flow) direction
        v = np.real(V[:, i]) if abs(mu[i].imag) < 1e-12 else np.real(V[:, i])
        d = np.hypot(v[sm] - v[lg], v[sm + m] - v[lg + m]) / np.linalg.norm(v)
        if d > score:
            best, score = i, d
    v = np.real(V[:, best])
    v = v / np.linalg.norm(v)
    evs = events_for(m, (sm, lg))
    t0 = run(part, w[:n], K, e, T, evs)
    t1 = run(part, w[:n] + 1e-7 * v, K, e, T, evs)
    nl = len(LEVELS)
    lag0, lag1 = [], []
    for j in range(nl):
        a0, b0 = np.asarray(t0[j]), np.asarray(t0[nl + j])
        a1, b1 = np.asarray(t1[j]), np.asarray(t1[nl + j])
        k = min(len(a0), len(b0), len(a1), len(b1))
        # pair each event of cluster a with the nearest event of cluster b
        la = np.array([a0[i] - b0[np.argmin(abs(b0 - a0[i]))] for i in range(k)])
        lb = np.array([a1[i] - b1[np.argmin(abs(b1 - a1[i]))] for i in range(k)])
        lag0.append((a0[:k], la))
        lag1.append(lb)
    # time-ordered sequence of (time, type, deviation)
    seq = sorted((lag0[j][0][i], j, lag1[j][i] - lag0[j][1][i]) for j in range(nl) for i in range(len(lag1[j])))
    seg = {f"{LEVELS[j][2][0]}->{LEVELS[(j + 1) % nl][2][0]}": [] for j in range(nl)}
    for (ta, ja, da), (tb, jb, db) in zip(seq[:-1], seq[1:]):
        if jb == (ja + 1) % nl and da != 0:
            seg[f"{LEVELS[ja][2][0]}->{LEVELS[jb][2][0]}"].append(db / da)
    factors = {k: float(np.median(v)) if v else None for k, v in seg.items()}
    prod = float(np.prod([f for f in factors.values() if f is not None]))
    res = dict(label=label, sizes=part.sizes.tolist(), pair=[int(part.sizes[sm]), int(part.sizes[lg])],
               lag_over_T=gap, mu=[float(mu[best].real), float(mu[best].imag)], pair_weight=float(score),
               factors=factors, product=prod, segment_transfer=segment_factors(part, w, K, e, sm, lg), lag_at_events={LEVELS[j][2]: float(np.median(lag0[j][1])) for j in range(nl)})
    print(json.dumps(res), flush=True)
    return res


def main():
    out = []
    f = np.load(ROOT / "analysis/three_cluster_stability/B_dir1_tol2e-12_step0.05/point000.npz")
    part = Partition(f["sizes"].tolist())
    w = part.shoot(f["w"], -6.5, .3, sv.TOL)
    out.append(analyse(part, w, -6.5, .3, "3B (paper 1)"))
    rows = [r for ff in sorted((ROOT / "analysis/firing_gaps").glob("chunk_*.json")) for r in json.loads(ff.read_text())
            if r["status"] == "ok"]
    runs = fg.runs()
    for eps, q, sizes in sv.EXAMPLES:
        r = [x for x in rows if abs(x["eps"] - eps) < 1e-9 and abs(x["q"] - q) < 1e-9 and x["sizes_firing_order"] == sizes][0]
        x = runs[r["index"]]
        c = np.asarray(x["centroids"], float)
        part = Partition(c[:, 2].astype(int).tolist())
        w = sv.orbit_from(part, np.r_[c[:, 0], c[:, 1]], x["K"], eps)
        out.append(analyse(part, w, x["K"], eps, f"{len(sizes)} clusters {sizes}"))
    (ROOT / "analysis/firing_gaps/split_volley_floquet.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

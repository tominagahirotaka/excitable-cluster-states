#!/usr/bin/env python3
"""Why do two clusters that fire almost together (one 'volley') not merge? (exploratory, 2026-10-24)

For each example state (branch 3B of paper 1, and ensemble final states with grouped firing):
  1. split orbit: reduced m-cluster orbit by shooting (from the saved centroids / point000), full audit
     (eps_three_cluster.Partition.audit): collective and internal multipliers. The direction that brings the two
     clusters of a volley together is a collective direction of this system, so collective_max < 1 means that
     narrowing the gap decays.
  2. distance between the two clusters of the volley along one period: max over the period and minimum over the
     period of max(|dx|, |dy|); fraction of the period with max(|dx|,|dy|) < 0.1.
  3. merged orbit: the partition with the two clusters merged (size = sum), started from the population-weighted
     centroid, transient 3000 and shooting; its audit (does it exist, is it stable, internal multiplier of the merged
     cluster).
  4. push test: at the section point of the split orbit, the offset of the smaller cluster of the volley from the
     larger one is shrunk by a factor 1 - f (f = 0.5 ... 0.9999); after 3000 time units, the pair has either returned
     to the split orbit (largest gap over the last three periods within 1% of that of the split orbit) or merged
     (gap < 1e-6).
-> analysis/firing_gaps/split_volley_check.json
"""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eps_three_cluster import Partition, ROOT  # noqa: E402
import firing_gaps_census as fg  # noqa: E402
import heteroclinic_n50 as hc  # noqa: E402

OPT = dict(method="DOP853", rtol=1e-10, atol=1e-12, max_step=.05)
TOL = 2e-12
EXAMPLES = [(.4, -1.0, [18, 35, 9, 38]), (.4, -1.2, [32, 4, 39, 25]), (.25, -.9, [21, 17, 25, 11, 25, 1]),
            (.4, -1.2, [18, 40, 42])]


def orbit_from(part, v, K, e):
    v = solve_ivp(lambda _t, u: part.rhs(u, K, e), (0, 2000), v, **OPT).y[:, -1]
    z, _ = hc.to_section(part, v, K, e)
    _, T0 = hc.to_section(part, z, K, e)
    return part.shoot(np.r_[z, T0], K, e, TOL)


def pair_of_volley(part, w, K, e):
    """indices (smaller, larger) of the two consecutively firing clusters with the smallest firing gap."""
    m, n = part.m, part.n
    T = w[-1]
    evs = []
    for k in range(m):
        def ev(_t, u, k=k):
            return u[k]
        ev.direction = 1
        evs.append(ev)
    s = solve_ivp(lambda _t, u: part.rhs(u, K, e), (0, 2 * T), w[:n], events=evs, rtol=1e-11, atol=1e-13,
                  method="DOP853", max_step=.02, dense_output=True)
    t = np.array([s.t_events[k][s.t_events[k] > 1e-9][0] % T for k in range(m)])
    o = np.argsort(t)
    gaps = np.diff(np.r_[t[o], t[o][0] + T])
    j = int(np.argmin(gaps))
    a, b = o[j], o[(j + 1) % m]
    tt = np.linspace(0, T, 8001)
    Z = s.sol(tt)
    d = np.maximum(abs(Z[a] - Z[b]), abs(Z[a + m] - Z[b + m]))
    small, large = sorted((a, b), key=lambda c: part.sizes[c])
    return int(small), int(large), float(gaps[j] / T), dict(max=float(d.max()), min=float(d.min()),
                                                            frac_below_0p1=float(np.mean(d < .1)))


def check(part, w, K, e, label):
    m = part.m
    au = part.audit(w, K, e, TOL)
    sm, lg, gap, dist = pair_of_volley(part, w, K, e)
    res = dict(label=label, eps=e, K=K, q=e * K, sizes=part.sizes.tolist(), period=float(w[-1]),
               collective_max=au["collective_max"], internal_max=au["internal_max"], stable=au["stable"],
               valid=au["valid"], volley=[int(part.sizes[sm]), int(part.sizes[lg])], volley_gap_over_T=gap,
               volley_distance=dist)
    # merged partition
    keep = [c for c in range(m) if c != sm]
    sizes2 = [int(part.sizes[c] + (part.sizes[sm] if c == lg else 0)) for c in keep]
    p2 = Partition(sizes2)
    x, y = w[:m].copy(), w[m:2 * m].copy()
    wl, ws = part.sizes[lg], part.sizes[sm]
    x[lg] = (wl * x[lg] + ws * x[sm]) / (wl + ws)
    y[lg] = (wl * y[lg] + ws * y[sm]) / (wl + ws)
    w2 = orbit_from(p2, np.r_[x[keep], y[keep]], K, e)
    if w2 is None:
        res["merged"] = dict(sizes=sizes2, status="no periodic orbit found")
    else:
        a2 = p2.audit(w2, K, e, TOL)
        lgi = keep.index(lg)
        res["merged"] = dict(sizes=sizes2, period=float(w2[-1]), collective_max=a2["collective_max"],
                             internal_max=a2["internal_max"], merged_cluster_internal=a2["internal_max"][lgi],
                             stable=a2["stable"], valid=a2["valid"])
    # push test: shrink the offset of the smaller cluster from the larger one (at the section point) by a factor
    # (1 - f) and integrate; returns to the split orbit, or merges (two clusters coincide in the reduced system)
    push = []
    d0 = np.array([w[sm] - w[lg], w[sm + m] - w[lg + m]])
    T = w[-1]
    for f in (.5, .8, .9, .95, .98, .99, .995, .999, .9999):
        z = w[:2 * m].copy()
        z[sm], z[sm + m] = z[lg] + (1 - f) * d0[0], z[lg + m] + (1 - f) * d0[1]
        s = solve_ivp(lambda _t, u: part.rhs(u, K, e), (0, 3000), z, **OPT, dense_output=True)
        tt = np.linspace(3000 - 3 * T, 3000, 6001)
        Z = s.sol(tt)
        d = np.maximum(abs(Z[sm] - Z[lg]), abs(Z[sm + m] - Z[lg + m]))
        fate = "merged" if d.max() < 1e-6 else ("split" if abs(d.max() / res["volley_distance"]["max"] - 1) < .01
                                                     else "other")
        push.append(dict(f=f, offset=float((1 - f) * np.max(abs(d0))), gap_max_last=float(d.max()), fate=fate))
    res["push"] = push
    print(json.dumps(res), flush=True)
    return res


def main():
    out = []
    # branch 3B
    f = np.load(ROOT / "analysis/three_cluster_stability/B_dir1_tol2e-12_step0.05/point000.npz")
    part = Partition(f["sizes"].tolist())
    w = part.shoot(f["w"], -6.5, .3, TOL)
    out.append(check(part, w, -6.5, .3, "3B (paper 1)"))
    rows = [r for ff in sorted((ROOT / "analysis/firing_gaps").glob("chunk_*.json")) for r in json.loads(ff.read_text())
            if r["status"] == "ok"]
    runs = fg.runs()
    for eps, q, sizes in EXAMPLES:
        r = [x for x in rows if abs(x["eps"] - eps) < 1e-9 and abs(x["q"] - q) < 1e-9 and x["sizes_firing_order"] == sizes][0]
        x = runs[r["index"]]
        c = np.asarray(x["centroids"], float)
        part = Partition(c[:, 2].astype(int).tolist())
        K = x["K"]
        w = orbit_from(part, np.r_[c[:, 0], c[:, 1]], K, eps)
        if w is None:
            print("split orbit not found", sizes)
            continue
        out.append(check(part, w, K, eps, f"{len(sizes)} clusters {sizes}"))
    (ROOT / "analysis/firing_gaps/split_volley_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

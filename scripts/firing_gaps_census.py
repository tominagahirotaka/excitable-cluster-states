#!/usr/bin/env python3
"""Firing gaps of the final states of the N = 100 ensemble (exploratory, 2026-10-24).

Are states like branch 3B (12:43:45, where the small cluster fires just before a large one, so that one period has
fewer firing volleys than clusters) common? For every run of analysis/eps_cluster_ensemble/runs_band.json with both
convergence flags true and at least two clusters: the reduced system of its partition is started from the saved
centroids (rows x, y, size), integrated for 300 time units (DOP853, rtol 1e-9) and then over 4 more returns of
cluster 1; within the last return the upward x = 0 crossing of every cluster is located. Recorded: period estimate
(last return time of cluster 1), drift of that return time over the last three returns, sizes in firing order,
intervals Delta_k / T, g_min = n min Delta_k / T, the number of volleys (intervals > 0.5 T / n), and the number of
clusters that did not cross x = 0 upward (subthreshold) in that return.

  python3 scripts/firing_gaps_census.py --chunk 0 --nchunks 400   -> analysis/firing_gaps/chunk_000.json
  python3 scripts/firing_gaps_census.py jobs                         (analysis/firing_gaps_jobs.txt)
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eps_three_cluster import Partition, ROOT  # noqa: E402

OUT = ROOT / "analysis/firing_gaps"
NCHUNK = 400


def runs():
    r = json.loads((ROOT / "analysis/eps_cluster_ensemble/runs_band.json").read_text())
    r = r if isinstance(r, list) else r["runs"]
    return [x for x in r if x["clusters"] >= 2 and x.get("thresholds_agree", True) and x.get("tail_constant", True)]


def one(x):
    c = np.asarray(x["centroids"], float)
    sizes = c[:, 2].astype(int)
    m = len(sizes)
    part = Partition(sizes.tolist())
    e, K = x["eps"], x["K"]
    opt = dict(method="DOP853", rtol=1e-9, atol=1e-11, max_step=.05)
    v = solve_ivp(lambda _t, u: part.rhs(u, K, e), (0, 300), np.r_[c[:, 0], c[:, 1]], **opt).y[:, -1]
    evs = []
    for k in range(m):
        def ev(_t, u, k=k):
            return u[k]
        ev.direction = 1
        evs.append(ev)
    s = solve_ivp(lambda _t, u: part.rhs(u, K, e), (0, 400), v, events=evs, **opt)
    t1 = s.t_events[0]
    if len(t1) < 5:
        return dict(status="no_returns", sizes=sizes.tolist())
    r = np.diff(t1[-4:])
    a, b = t1[-2], t1[-1]
    T = b - a
    t = []
    for k in range(m):
        tk = s.t_events[k][(s.t_events[k] >= a - 1e-9) & (s.t_events[k] < b - 1e-9)]
        t.append(tk[0] - a if len(tk) else np.nan)
    t = np.asarray(t)
    fired = ~np.isnan(t)
    o = np.argsort(t[fired])
    tf = t[fired][o]
    D = np.diff(np.r_[tf, tf[0] + T]) / T
    n = int(fired.sum())
    return dict(status="ok", eps=e, K=K, q=e * K, sizes=sizes.tolist(), period=float(T),
                return_drift=float(np.ptp(r)), sizes_firing_order=sizes[fired][o].tolist(),
                intervals_over_T=D.tolist(), g_min=float(n * D.min()), volleys=int(np.sum(D > .5 / n)),
                subthreshold=int((~fired).sum()))


def main():
    if sys.argv[1:2] == ["jobs"]:
        (ROOT / "analysis/firing_gaps_jobs.txt").write_text(
            "\n".join(f"scripts/firing_gaps_census.py --chunk {i}" for i in range(NCHUNK)) + "\n")
        print(len(runs()), "runs in", NCHUNK, "chunks")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=0)
    a = ap.parse_args()
    rr = runs()
    res = []
    for i in range(a.chunk, len(rr), NCHUNK):
        x = rr[i]
        try:
            d = one(x)
        except Exception as exc:  # keep the chunk going; record the failure
            d = dict(status=f"error {exc}")
        d.update(index=i, seed=x["seed"], family=x["family"])
        res.append(d)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"chunk_{a.chunk:03d}.json").write_text(json.dumps(res))
    print(a.chunk, len(res), flush=True)


if __name__ == "__main__":
    main()

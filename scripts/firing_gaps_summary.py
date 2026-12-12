#!/usr/bin/env python3
"""Firing intervals of the S9 ensemble (N = 100) for Supplementary Material S9.3 (2026-10-24).

Input: analysis/firing_gaps/chunk_*.json (scripts/firing_gaps_census.py) and the exclusions of S9
(analysis/switching_check/selected.json: runs excluded as flagged, unstable or transversely unstable).
Runs: the S9 grid (eps in {0.2, ..., 0.4}, eps K in {-0.4, ..., -1.0, -1.2}, seeds 5001-5050) with a period-1
return (drift of the last return times < 1e-4), not excluded in S9. Firing volleys: consecutive firings closer than
T/(2n). Output: analysis/firing_gaps/s9_firing_summary.json (rows and statistics; read by plot_firing_patterns.py).
"""
from pathlib import Path
import collections
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "analysis/firing_gaps"
EPS = (.2, .25, .3, .35, .4)
QS = (-.4, -.5, -.6, -.7, -.8, -.9, -1., -1.2)


def main():
    rows = [r for f in sorted(D.glob("chunk_*.json")) for r in json.loads(f.read_text())]
    excl = {(round(x["eps"], 3), round(x["eps"] * x["K"], 3), x["seed"])
            for x in json.loads((ROOT / "analysis/switching_check/selected.json").read_text()) if x["N"] == 100}
    grid = []
    for r in rows:
        if r["status"] != "ok" or r["return_drift"] >= 1e-4:
            continue
        key = (round(r["eps"], 3), round(r["q"], 3), r["seed"])
        if key[0] not in EPS or round(r["q"], 2) not in QS or not 5001 <= r["seed"] < 5051 or key in excl:
            continue
        grid.append({k: r[k] for k in ("eps", "q", "seed", "sizes_firing_order", "intervals_over_T", "g_min", "volleys")})
    stats = {}
    for n in sorted({len(r["sizes_firing_order"]) for r in grid}):
        g = np.array([r["g_min"] for r in grid if len(r["sizes_firing_order"]) == n])
        v = collections.Counter(r["volleys"] for r in grid if len(r["sizes_firing_order"]) == n)
        stats[str(n)] = dict(runs=int(g.size), lt03=float(np.mean(g < .3)), mid=float(np.mean((g >= .3) & (g < .7))),
                             ge07=float(np.mean(g >= .7)), median=float(np.median(g)), volleys=dict(sorted(v.items())))
    tot = len(grid)
    nc = collections.Counter(len(r["sizes_firing_order"]) for r in grid)
    nv = collections.Counter(r["volleys"] for r in grid)
    summary = dict(runs=tot, by_clusters=stats,
                   share_3or5_clusters=(nc[3] + nc[5]) / tot, share_3or5_volleys=(nv[3] + nv[5]) / tot,
                   share_odd_clusters=sum(v for k, v in nc.items() if k % 2) / tot,
                   share_odd_volleys=sum(v for k, v in nv.items() if k % 2) / tot,
                   share_4_clusters=nc[4] / tot, share_4_volleys=nv[4] / tot)
    (D / "s9_firing_summary.json").write_text(json.dumps(dict(summary=summary, rows=grid)))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

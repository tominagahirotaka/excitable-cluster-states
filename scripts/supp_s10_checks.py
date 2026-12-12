#!/usr/bin/env python3
"""Checks reported in Supplementary Material S10 (2026-10-22).

  excitable : the uncoupled element (beta, gamma) = (0.7, 0.5) has a unique, linearly stable equilibrium for every eps;
              direct integration (LSODA, rtol 1e-9, atol 1e-11) from 40 uniform initial points in [-3,3]x[-2.5,2.5]
              (PCG64 seed 0) for each eps in EPS, up to time 4000/eps (eps < 1) or 4000 eps (eps >= 1).
  counts    : distribution of final cluster counts for N = 50, 100, 200, 400, 1000 on the grid
              eps in {0.2, 0.25, 0.3, 0.35, 0.4} x eps K in {-0.4, ..., -1.0, -1.2}, seeds 5001-5050
              (analysis/eps_cluster_ensemble/runs_N*.json and, for N = 100, runs_band.json), and the counts at
              eps = 0.3 for N = 4000 and 16000 (analysis/n_effect_eps03/runs_*.json, uniform initial points).
              Runs are flagged when the count depends on the threshold or changes over the final checkpoints.
              Unflagged runs with 6-10 clusters that were not confirmed as stable periodic states by
              scripts/many_cluster_check.py (analysis/many_cluster_check/summary.json: internally or collectively
              unstable, or no periodic orbit found) are also excluded and counted in 'unstable_excluded'. Runs
              without a periodic orbit are kept when scripts/no_recurrence_check.py gives negative transverse
              exponents for every cluster of size >= 2 and the perturbed continuation kept the count
              (analysis/many_cluster_check/norec_<index>.json; counted in 'nonperiodic_kept').
              Runs with 2-5 clusters are treated in the same way with scripts/low_cluster_check.py
              (analysis/low_cluster_check/chunk_*.json and perturb_<index>.json): excluded when the periodic orbit is
              internally or collectively unstable; without a periodic orbit, kept when every cluster of size >= 2 has
              a negative transverse exponent and the perturbed continuation kept the count.

  python3 scripts/supp_s10_checks.py        (light; runs locally)
  Output: analysis/supp_s10/checks.json
"""
from pathlib import Path
import collections
import json

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/supp_s10"
B, G = .7, .5
EPS = [.02, .05, .1, .2, .3, .45, .7, 1, 1.5, 2, 3, 5]


def excitable():
    xs = brentq(lambda x: x - x ** 3 / 3 - (x + B) / G, -3, 0)
    ys = (xs + B) / G
    rng = np.random.default_rng(0)
    rows = []
    for e in EPS:
        def f(_t, v):
            return [(v[0] - v[0] ** 3 / 3 - v[1]) / e, e * (v[0] + B - G * v[1])]
        tmax = 4000 / e if e < 1 else 4000 * e
        d = [float(np.hypot(*(solve_ivp(f, (0, tmax), z0, method="LSODA", rtol=1e-9, atol=1e-11).y[:, -1]
                              - [xs, ys])))
             for z0 in rng.uniform([-3, -2.5], [3, 2.5], (40, 2))]
        rows.append(dict(eps=e, tmax=tmax, max_final_distance=max(d),
                         trace=(1 - xs ** 2) / e - e * G, det=1 - G * (1 - xs ** 2)))
    return dict(x_star=xs, y_star=ys, rows=rows)


def counts():
    eps = {.2, .25, .3, .35, .4}
    qs = {-.4, -.5, -.6, -.7, -.8, -.9, -1., -1.2}
    chk, nonper = {}, set()
    for x in json.loads((ROOT / "analysis/many_cluster_check/summary.json").read_text()):
        key = (x["N"], x["eps"], x["epsK"], x["seed"])
        chk[key] = x["audit"]
        f = ROOT / f"analysis/many_cluster_check/norec_{x['index']:04d}.json"
        if x["audit"] == "no_recurrence" and x["kept"] and f.exists():
            nr = json.loads(f.read_text())
            if max(v for v, s in zip(nr["estimates"][-1]["internal"], nr["sizes"]) if s > 1) < 0:
                chk[key] = "stable"
                nonper.add(key)
    pert = {x["low_index"]: x for x in (json.loads(f.read_text())
                                        for f in (ROOT / "analysis/low_cluster_check").glob("perturb_0*.json"))}
    for f in sorted((ROOT / "analysis/low_cluster_check").glob("chunk_*.json")):
        for x in json.loads(f.read_text()):
            key = (x["N"], x["eps"], round(x["eps"] * x["K"], 3), x["seed"])
            if not x["unflagged"]:
                continue
            if x["status"] == "ok":
                chk[key] = "stable" if x["stable"] else "unstable"
            elif x["status"] == "no_recurrence":
                p = pert[x["index"]]
                if (all(c["clusters"] == x["clusters"] for c in p["perturbed"])
                        and (x["internal_exp_max"] is None or x["internal_exp_max"] < 0)):
                    chk[key] = "stable"
                    nonper.add(key)
                else:
                    chk[key] = "no_recurrence"
            else:
                chk[key] = x["status"]
    out = []
    for n in (50, 100, 200, 400, 1000):
        f = "runs_band.json" if n == 100 else f"runs_N{n}.json"
        r = json.loads((ROOT / "analysis/eps_cluster_ensemble" / f).read_text())
        r = r if isinstance(r, list) else r["runs"]
        sel = [x for x in r if round(x["eps"], 3) in eps and round(x["eps"] * x["K"], 3) in qs
               and 5001 <= x["seed"] < 5051]
        ok = [x for x in sel if x.get("thresholds_agree", True) and x.get("tail_constant", True)]
        bad = [x for x in ok if chk.get((n, x["eps"], round(x["eps"] * x["K"], 3), x["seed"]), "stable") != "stable"]
        kept = sum((n, x["eps"], round(x["eps"] * x["K"], 3), x["seed"]) in nonper for x in ok)
        ok = [x["clusters"] for x in ok if x not in bad]
        c = collections.Counter(ok)
        out.append(dict(N=n, runs=len(sel), unflagged=len(ok) + len(bad), unstable_excluded=len(bad), nonperiodic_kept=kept,
                        mean=float(np.mean(ok)),
                        share={str(k): c[k] / len(ok) for k in sorted(c)}, max_unflagged=max(ok)))
    big = []
    for n in (4000, 16000):
        r = []
        for f in ("runs_main.json", "runs_qfine.json", "runs_qfine2.json"):
            r += json.loads((ROOT / "analysis/n_effect_eps03" / f).read_text())
        s = [x for x in r if x["N"] == n and x["family"] == "random"]
        big.append(dict(N=n, runs=len(s), counts=dict(collections.Counter(str(x["clusters"]) for x in s)),
                        epsK=sorted({round(x["eps"] * x["K"], 4) for x in s})))
    return dict(grid=out, eps03_large_N=big)


def main():
    res = dict(excitable=excitable(), counts=counts())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checks.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

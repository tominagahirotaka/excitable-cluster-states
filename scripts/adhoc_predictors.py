"""Ad hoc: candidate predictors of the internal multipliers of the five- and seven-cluster orbits (multi_harmonics.py)."""
import glob, json
import numpy as np

D = [json.load(open(f)) for f in sorted(glob.glob('analysis/waveform_harmonics/multi/m*.json'))]


def feats(r):
    p, up, dn, T = np.array(r['fractions']), np.array(r['t_up']), np.array(r['t_down']), r['period']
    m = len(p)
    out = []
    for a in range(m):
        lag = (up[a] - dn) % T  # time since each cluster's return
        lag[a] = np.inf
        rel = int(np.argmin(lag))  # cluster that returned last before a fires
        exc = [b for b in range(m) if b != a and ((up[a] - up[b]) % T) < ((dn[b] - up[b]) % T)]
        out.append(dict(p_self=p[a], p_pred=r['p_pred'][a], p_rel=p[rel], gap=lag[rel],
                        p_exc=p[exc].sum(), cm=r['rel_cm'][a]))
    return out


def r2(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b, 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()


for m in (5, 7):
    for K in (-3., -4.):
        for only_stable in (False, True):
            F, L = [], []
            for d in D:
                if d['m'] != m or d['K'] != K:
                    continue
                for r in d['rows']:
                    if not r['valid'] or (only_stable and not r['stable']):
                        continue
                    F += feats(r)
                    L += list(np.log(r['internal_max']))
            L = np.array(L)
            col = {k: np.array([f[k] for f in F]) for k in F[0]}
            one = np.ones(len(L))
            res = []
            for lab, ks in [('pred', ['p_pred']), ('rel', ['p_rel']), ('gap', ['gap']), ('exc', ['p_exc']),
                            ('self+rel', ['p_self', 'p_rel']), ('rel+gap', ['p_rel', 'gap']),
                            ('self+rel+gap+exc', ['p_self', 'p_rel', 'gap', 'p_exc']), ('cm', ['cm']),
                            ('all+cm', ['p_self', 'p_rel', 'gap', 'p_exc', 'cm'])]:
                b, R = r2(np.c_[one, *[col[k] for k in ks]], L)
                res.append(f"{lab}:{R:.2f}")
            print(f"m={m} K={K:g} {'stable' if only_stable else 'all   '} n={len(L)}  " + "  ".join(res))

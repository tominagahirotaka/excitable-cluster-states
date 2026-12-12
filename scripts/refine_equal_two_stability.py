"""Refine internal Floquet crossings of the equal-population alternating orbit.

Correct at each K by half-exchange shooting; never replace with a merged state.
The two brackets are selected from the saved exploratory Floquet sweep.
"""
import json
import numpy as np
from equal_two_periodic_audit import OUT, shoot, audit

summaries=[]
for tol in (2e-10,2e-12):
    for label,stable_k,unstable_k in [('strong',-7.,-7.2),('weak',-1.8,-1.6)]:
        start=np.load(OUT/f'confirmed_orbit_K{stable_k:g}_tol2e-10.npz')['w']
        end=np.load(OUT/f'confirmed_orbit_K{unstable_k:g}_tol2e-10.npz')['w']
        rows=[]
        while abs(stable_k-unstable_k)>.0001:
            k=(stable_k+unstable_k)/2
            initial=(start+end)/2;initial[-1]/=2
            w=shoot(initial,k,tol,exchange=True)
            if w is None:raise RuntimeError(f'Shooting failed: {k}')
            w[-1]*=2
            row=audit(w,k,tol,f'boundary_{label}_tol{tol:g}_step{len(rows):02d}')
            if not row['valid']:raise RuntimeError(f'Invalid orbit: {k}')
            rows.append(row)
            if row['full_N100_stable']:stable_k,start=k,w
            else:unstable_k,end=k,w
        summary=dict(label=label,rtol=tol,stable_K=stable_k,unstable_K=unstable_k,
                     bracket_width=abs(stable_k-unstable_k),
                     rounded_K=round((stable_k+unstable_k)/2,2),rows=rows)
        summaries.append(summary)
        (OUT/'stability_boundaries.json').write_text(json.dumps(summaries,indent=2))
        print(json.dumps({key:value for key,value in summary.items() if key!='rows'}),flush=True)

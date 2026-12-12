"""Assemble four audited coexistence examples, without connecting branches."""
from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'manuscript/figures'
spec=[
 ('analysis/equal_two_cluster/confirmed_orbit_K-3_tol2e-12.npz',[50,50]),
 ('analysis/three_cluster_stability/independent/C_K-3.npz',[34,33,33]),
 ('manuscript/figures/orbit_seed1001.npz',[19,25,17,23,16]),
 ('manuscript/figures/orbit_seed1004.npz',[12,13,13,19,17,15,11])]
fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
audit=[]
for ax,(path,sizes) in zip(axes.flat,spec):
    d=np.load(ROOT/path);t,z=d['t'],d['z'];m=len(sizes)
    assert z.shape[0]==2*m and sum(sizes)==100
    ret=float(np.max(abs(z[:,-1]-z[:,0])))
    assert ret<1e-7
    for a,n in enumerate(sizes):
        ax.plot(t-t[0],z[a],lw=1.1,label=str(n))
    ax.set(xlabel='Time (arbitrary units)',ylabel=r'$X_a$',title=f'{m} clusters')
    ax.legend(title='Population',fontsize=7,title_fontsize=7,ncol=min(m,4),loc='lower center',
              bbox_to_anchor=(.5,1.07),frameon=False)
    audit.append(dict(source=path,sha256=hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),
                      sizes=sizes,period=float(t[-1]-t[0]),return_error=ret))
for ext in ('png','pdf','svg'):fig.savefig(out/f'coexistence_2_3_5_7.{ext}',dpi=200)
plt.close(fig)
(out/'coexistence_2_3_5_7_sources.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2))

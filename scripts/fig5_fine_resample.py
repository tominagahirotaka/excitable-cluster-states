"""Fine resampling of the two windows plotted in Fig. 5 of paper 1 (2026-11-03, author's approval).

three_basin_full100.py stored the full state only at its sample times (first two doubled periods: 201 points, about
0.38 apart; final 200 time units: 0.5 apart), so the plotted curves joined coarse samples. This script integrates the
same windows again with the same equations and settings (DOP853, rtol 2e-12, atol rtol/100, max step 0.15) and an
output step of 0.01, for the positive side (sign 1) at rtol 2e-12:
  upper  both K: from the stored initial state (sign1_end<first>.npz, t = 0) to two doubled periods;
  lower  point02 (the K closer to K_PD): from the stored state at the first sample of the plotted window
         (t >= second - 2 parent periods, sign1_end<second>.npz) to the final checkpoint.
Checks against the stored run: the restarted trajectories are compared with the stored samples at the common times
(maximum absolute difference over all 200 coordinates), and the lower window also with the stored final state.
  -> analysis/three_basin_full100/fig5_fine.npz, fig5_fine.json

  cd scripts && python3 fig5_fine_resample.py
"""
import hashlib,json
import numpy as np
from scipy.integrate import solve_ivp
from three_cluster_stability import ROOT

out=ROOT/'analysis/three_basin_full100'
DT=.01;RTOL=2e-12
sizes=np.array([34,33,33]);starts=np.array([0,34,67])
def rhs_k(k):
    def rhs(t,z):
        x,y=z[:100],z[100:]
        return np.concatenate(((x-x*x*x/3-y)/.3+k*(np.mean(x)-x),.3*(x+.7-.5*y)))
    return rhs
def run(k,t0,t1,z0):
    t=np.unique(np.r_[np.arange(t0,t1,DT),t1])
    sol=solve_ivp(rhs_k(k),(t0,t1),z0,method='DOP853',rtol=RTOL,atol=RTOL*.01,max_step=.15,t_eval=t,
                  dense_output=True)
    assert sol.success
    return sol
def group_stats(z):
    xm=np.add.reduceat(z[:100],starts)/sizes[:,None];ym=np.add.reduceat(z[100:],starts)/sizes[:,None]
    rms=np.empty((3,z.shape[1]))
    for g,(f,n) in enumerate(zip(starts,sizes)):
        rms[g]=np.sqrt(np.mean((z[f:f+n]-xm[g])**2+(z[100+f:100+f+n]-ym[g])**2,axis=0))
    return xm,rms
def stored(index):
    folder=f'point{index:02d}_tol2e-12'
    r=[r for r in json.loads((out/folder/'results.json').read_text()) if r['sign']==1][0]
    return r,folder
res=dict(script='scripts/fig5_fine_resample.py',dt=DT,rtol=RTOL,atol=RTOL*.01,max_step=.15,upper={},lower={})
arrays={}
for index in (3,2):
    r,folder=stored(index);d=np.load(out/folder/f'sign1_end{r["first"]}.npz')
    T2=float(d['t'][200])  # last sample of the first window = 2 doubled periods
    sol=run(r['K'],0.,T2,d['initial'])
    common=d['t'][d['t']<=T2]
    diff=float(np.max(abs(sol.sol(common)-d['z'][:,:len(common)])))
    xm,rms=group_stats(sol.y)
    arrays[f'upper{index:02d}_t']=sol.t;arrays[f'upper{index:02d}_rms']=rms
    res['upper'][f'point{index:02d}']=dict(K=r['K'],t_end=T2,n=len(sol.t),max_diff_stored_samples=diff,
        rms_max=rms.max(axis=1).tolist(),t_of_max=[float(sol.t[i]) for i in rms.argmax(axis=1)],
        rms_end=rms[:,-1].tolist(),stored_rms_max=d['group_rms'][:,:len(common)].max(axis=1).tolist())
    print(index,'upper diff %.1e'%diff,'rms max',np.round(rms.max(axis=1),12).tolist(),flush=True)
# the two K have slightly different window ends; compare on the common times of the 0.01 grid
n=min(arrays['upper03_t'].size,arrays['upper02_t'].size)-1
assert np.allclose(arrays['upper03_t'][:n],arrays['upper02_t'][:n])
r2=np.log10(arrays['upper03_rms'][:,:n]/arrays['upper02_rms'][:,:n])
res['upper']['other_k_max_factor']=(10**np.max(abs(r2),axis=1)).tolist()
r,folder=stored(2);d=np.load(out/folder/f'sign1_end{r["second"]}.npz')
T=float(d['parent'][-1]);i0=int(np.argmax(d['t']>=r['second']-2*T))
sol=run(r['K'],float(d['t'][i0]),float(d['t'][-1]),d['z'][:,i0])
common=d['t'][i0:]
diff=float(np.max(abs(sol.sol(common)-d['z'][:,i0:])));fdiff=float(np.max(abs(sol.y[:,-1]-d['final'])))
xm,_=group_stats(sol.y)
arrays['lower_t']=sol.t-r['second'];arrays['lower_xmean']=xm
res['lower']=dict(K=r['K'],t_start=float(d['t'][i0]),t_end=float(d['t'][-1]),parent_period=T,n=len(sol.t),
    max_diff_stored_samples=diff,max_diff_stored_final=fdiff)
print('lower diff %.1e final %.1e'%(diff,fdiff),flush=True)
np.savez_compressed(out/'fig5_fine.npz',**arrays)
res['sha256']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
    ('scripts/fig5_fine_resample.py','scripts/three_basin_full100.py')}
(out/'fig5_fine.json').write_text(json.dumps(res,indent=2))

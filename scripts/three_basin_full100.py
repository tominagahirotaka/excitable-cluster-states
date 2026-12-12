"""Full 200-state check of two near-flip basin-side tests; no enforced groups."""
import argparse,json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from three_cluster_stability import ROOT,ThreeOrbit

p=argparse.ArgumentParser()
p.add_argument('--index',type=int,choices=(2,3),required=True)
p.add_argument('--rtol',type=float,default=2e-12)
args=p.parse_args()
base=ROOT/'analysis/three_doubled_branch/confirmed_sign1_tol2e-12'
d=np.load(base/f'point{args.index:02d}.npz')
par=np.load(base/f'point{args.index:02d}_parameters.npz')
reduced=json.loads((ROOT/f'analysis/three_basin_other_k/point{args.index:02d}_tol2e-12/results.json').read_text())
out=ROOT/f'analysis/three_basin_full100/point{args.index:02d}_tol{args.rtol:g}'
out.mkdir(parents=True,exist_ok=True)
k=float(d['K']);w=d['w'];parent=par['parent']
sizes=np.array([34,33,33]);starts=np.array([0,34,67])
model=ThreeOrbit('C',args.rtol)
def lift(z):return np.r_[np.repeat(z[:3],sizes),np.repeat(z[3:],sizes)]
def means(z):
    return np.r_[np.add.reduceat(z[:100],starts)/sizes,np.add.reduceat(z[100:],starts)/sizes]
def rhs(t,z):
    x,y=z[:100],z[100:]
    return np.concatenate(((x-x*x*x/3-y)/.3+k*(np.mean(x)-x),.3*(x+.7-.5*y)))
for z in (w[:6],parent[:6]):
    assert max(abs(rhs(0,lift(z))-lift(model.rhs(z,k))))<1e-13
def event(t,z):return np.mean(z[:34])
event.direction=1
xs=brentq(lambda x:x-x**3/3-(x+.7)/.5,-2,0)
eq=lift(np.r_[np.full(3,xs),np.full(3,(xs+.7)/.5)])
noise_sd=1e-8;seed=20260921
noise=noise_sd*np.random.default_rng(seed).normal(size=200)
np.savez_compressed(out/'setup.npz',noise=noise,seed=seed,noise_sd=noise_sd,
    sizes=sizes,K=k,parent=parent,saddle=w)
rows=[]
for old in reduced:
    sign=old['sign'];v=np.array(old['direction'])
    initial=lift(w[:6]+sign*old['delta']*v)+noise
    start=0;z0=initial;checks=[]
    for end in (old['first'],old['second']):
        sample=np.unique(np.r_[np.linspace(start,start+2*w[-1],201),
                                np.linspace(end-200,end,401)])
        sol=solve_ivp(rhs,(start,end),z0,method='DOP853',rtol=args.rtol,
            atol=args.rtol*.01,max_step=.15,events=event,t_eval=sample)
        assert sol.success
        times,states=sol.t_events[0],sol.y_events[0]
        recent=states[times>end-200] if len(states) else states
        dist=float(max(abs(sol.y[:,-1]-eq)));speed=float(max(abs(rhs(end,sol.y[:,-1]))))
        parent_error=float(np.max(abs(recent[-6:]-lift(parent[:6])))) if len(recent)>=6 else None
        recurrence=float(np.max(abs(recent[-5:]-recent[-6:-1]))) if len(recent)>=6 else None
        status=('rest' if dist<1e-8 and speed<1e-10 else
                'cycle' if parent_error is not None and parent_error<1e-7 and recurrence<1e-7 else 'unresolved')
        centers=np.array([means(z) for z in sol.y.T]).T
        spread=np.empty((3,len(sample)))
        for g,(first,n) in enumerate(zip(starts,sizes)):
            spread[g]=np.sqrt(np.mean((sol.y[first:first+n]-centers[g])**2+
                                     (sol.y[100+first:100+first+n]-centers[3+g])**2,axis=0))
        check=dict(end=end,status=status,rest_error=dist,speed=speed,
            full_parent_error=parent_error,full_recurrence=recurrence,
            initial_group_rms=spread[:,0].tolist(),final_group_rms=spread[:,-1].tolist(),
            tail_group_rms_max=np.max(spread[:,sample>=end-200],axis=1).tolist())
        checks.append(check)
        np.savez_compressed(out/f'sign{sign}_end{end}.npz',initial=initial,t=sol.t,
            z=sol.y,means=centers,group_rms=spread,section_times=times,sections=states,
            final=sol.y[:,-1],parent=parent)
        print(json.dumps(dict(index=args.index,sign=sign,**check)),flush=True)
        start=end;z0=sol.y[:,-1]
    row=dict(index=args.index,K=k,rtol=args.rtol,sign=sign,seed=seed,noise_sd=noise_sd,
        delta=old['delta'],first=old['first'],second=old['second'],
        reduced_outcome=old['checkpoints'][-1]['status'],checkpoints=checks)
    rows.append(row);(out/'results.json').write_text(json.dumps(rows,indent=2))

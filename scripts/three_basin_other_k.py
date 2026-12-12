"""Confirm local basin sides at two new K values using rate-based horizons."""
import argparse,json,math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from three_cluster_stability import ROOT,ThreeOrbit

p=argparse.ArgumentParser()
p.add_argument('--index',type=int,choices=(2,3),required=True)
p.add_argument('--rtol',type=float,default=2e-12)
args=p.parse_args()
base=ROOT/'analysis/three_doubled_branch/confirmed_sign1_tol2e-12'
raw=np.load(base/f'point{args.index:02d}.npz')
par=np.load(base/f'point{args.index:02d}_parameters.npz')
out=ROOT/f'analysis/three_basin_other_k/point{args.index:02d}_tol{args.rtol:g}'
out.mkdir(parents=True,exist_ok=True)
model=ThreeOrbit('C',args.rtol)
w=raw['w'];parent=par['parent'];k=float(raw['K'])
ev,V=np.linalg.eig(raw['monodromy']);j=np.argmax(abs(ev))
assert ev[j].real>1 and abs(ev[j].imag)<1e-10
v=V[:,j].real;v/=np.linalg.norm(v)
if v[np.argmax(abs(v))]<0:v=-v
scaling=json.loads((ROOT/'analysis/three_flip_scaling/points.json').read_text())
info=next(r for r in scaling if r['source']=='confirmed_sign1_tol2e-12' and r['index']==args.index)
delta=1e-6
estimated=math.log(info['mean_distance']/delta)/info['saddle_exponent']+math.log(info['mean_distance']/1e-9)/info['parent_decay_rate']
first=int(math.ceil(estimated/1000)*1000);second=int(math.ceil(first*1.5/1000)*1000)
def rhs(t,z):
    x0,x1,x2,y0,y1,y2=z;m=.34*x0+.33*x1+.33*x2
    return np.array([(x0-x0**3/3-y0)/.3+k*(m-x0),
        (x1-x1**3/3-y1)/.3+k*(m-x1),
        (x2-x2**3/3-y2)/.3+k*(m-x2),
        .3*(x0+.7-.5*y0),.3*(x1+.7-.5*y1),.3*(x2+.7-.5*y2)])
assert max(abs(rhs(0,w[:6])-model.rhs(w[:6],k)))<1e-14
def event(t,z):return z[0]
event.direction=1
xs=brentq(lambda x:x-x**3/3-(x+.7)/.5,-2,0)
eq=np.r_[np.full(3,xs),np.full(3,(xs+.7)/.5)]
ref=solve_ivp(rhs,(0,1.05*w[-1]),w[:6],method='DOP853',
             rtol=2e-13,atol=2e-15,max_step=.03,events=event)
ii=np.where((ref.t_events[0]>.1*w[-1])&(ref.t_events[0]<.9*w[-1]))[0]
assert ref.success and len(ii)==1
targets=np.array([w[:6],ref.y_events[0][ii[0]]])
rows=[]
for sign in (-1,1):
    initial=w[:6]+sign*delta*v;z0=initial;start=0;checkpoints=[]
    for end in (first,second):
        sol=solve_ivp(rhs,(start,end),z0,method='DOP853',rtol=args.rtol,
            atol=args.rtol*.01,max_step=.15,events=event,t_eval=[end])
        assert sol.success
        times,states=sol.t_events[0],sol.y_events[0]
        last=states[times>end-200] if len(states) else states
        dist=float(max(abs(sol.y[:,-1]-eq)))
        speed=float(max(abs(rhs(end,sol.y[:,-1]))))
        error=float(np.max(abs(last[-6:]-parent[:6]))) if len(last)>=6 else None
        rec=float(np.max(abs(last[-5:]-last[-6:-1]))) if len(last)>=6 else None
        status=('rest' if dist<1e-8 and speed<1e-10 else
                'cycle' if error is not None and error<1e-7 and rec<1e-7 else 'unresolved')
        checkpoints.append(dict(end=end,status=status,rest_error=dist,
            speed=speed,parent_error=error,recurrence=rec,recent_crossings=len(last)))
        if len(states):
            ds=np.min(np.max(abs(states[:,None]-targets[None]),axis=2),axis=1)
        else:ds=np.array([])
        np.savez_compressed(out/f'sign{sign}_end{end}.npz',initial=initial,
            t=times,z=states,final=sol.y[:,-1],saddle_distances=ds,
            targets=targets,parent=parent)
        start=end;z0=sol.y[:,-1]
        print(json.dumps(dict(index=args.index,sign=sign,**checkpoints[-1])),flush=True)
    row=dict(index=args.index,K=k,rtol=args.rtol,delta=delta,sign=sign,
        direction=v.tolist(),period=float(w[-1]),mu=float(ev[j].real),
        estimated_duration=estimated,first=first,second=second,
        saddle_exponent=info['saddle_exponent'],parent_decay_rate=info['parent_decay_rate'],
        checkpoints=checkpoints)
    rows.append(row);(out/'results.json').write_text(json.dumps(rows,indent=2))

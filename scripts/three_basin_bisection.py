"""One-dimensional basin bisection on a line displaced from the saddle.

Fixed criteria inherited from basin-side tests. Unresolved points stop the
bracket update. No trajectory reinitialization or edge projection is used.
"""
import argparse,json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from three_cluster_stability import ROOT,ThreeOrbit

p=argparse.ArgumentParser()
p.add_argument('--rtol',type=float,default=2e-12)
p.add_argument('--iterations',type=int,default=16)
p.add_argument('--check-only',action='store_true')
p.add_argument('--max-step',type=float,default=.15)
args=p.parse_args()
out=ROOT/f'analysis/three_basin_bisection/tol{args.rtol:g}'
out.mkdir(parents=True,exist_ok=True)
base=ROOT/'analysis/three_doubled_branch/confirmed_sign1_tol2e-12'
d=np.load(base/'point04.npz');par=np.load(base/'point04_parameters.npz')
w=d['w'];K=float(d['K']);parent=par['parent'];model=ThreeOrbit('C',args.rtol)
ev,V=np.linalg.eig(d['monodromy'])
iu=np.argmax(abs(ev));stable=np.where(abs(ev)<.9)[0]
js=stable[np.argmax(abs(ev[stable]))]
def direction(j):
    assert abs(ev[j].imag)<1e-10
    v=V[:,j].real;v/=np.linalg.norm(v)
    return v if v[np.argmax(abs(v))]>0 else -v
vu,vs=direction(iu),direction(js)
origin=w[:6]+1e-3*vs
def rhs(t,z):
    x0,x1,x2,y0,y1,y2=z
    mean=.34*x0+.33*x1+.33*x2
    return np.array([(x0-x0**3/3-y0)/.3+K*(mean-x0),
       (x1-x1**3/3-y1)/.3+K*(mean-x1),
       (x2-x2**3/3-y2)/.3+K*(mean-x2),
       .3*(x0+.7-.5*y0),.3*(x1+.7-.5*y1),.3*(x2+.7-.5*y2)])
for z in (w[:6],parent[:6],origin):
    assert np.max(abs(rhs(0,z)-model.rhs(z,K)))<1e-14
def event(t,z):return z[0]
event.direction=1
ref=solve_ivp(rhs,(0,w[-1]*1.05),w[:6],method='DOP853',
    rtol=2e-13,atol=2e-15,max_step=.03,events=event)
idx=np.where((ref.t_events[0]>.1*w[-1])&(ref.t_events[0]<.9*w[-1]))[0]
assert len(idx)==1
targets=np.array([w[:6],ref.y_events[0][idx[0]]])
xs=brentq(lambda x:x-x**3/3-(x+.7)/.5,-2,0)
eq=np.r_[np.full(3,xs),np.full(3,(xs+.7)/.5)]
np.savez_compressed(out/'setup.npz',origin=origin,vu=vu,vs=vs,
    saddle=w,parent=parent,targets=targets,K=K,eigenvalues=ev)
rows=[]
def trial(a,label):
    initial=origin+a*vu;z0=initial;start=0;tt=[];zz=[];check=[]
    for end in (3000,6000):
        sol=solve_ivp(rhs,(start,end),z0,method='DOP853',rtol=args.rtol,
            atol=args.rtol*.01,max_step=args.max_step,events=event,t_eval=[end])
        assert sol.success
        times=sol.t_events[0];states=sol.y_events[0]
        tt.extend(times);zz.extend(states)
        last=states[times>end-200] if len(states) else states
        rest=float(max(abs(sol.y[:,-1]-eq)))
        speed=float(max(abs(rhs(end,sol.y[:,-1]))))
        err=float(np.max(abs(last[-6:]-parent[:6]))) if len(last)>=6 else None
        ret=float(np.max(abs(last[-5:]-last[-6:-1]))) if len(last)>=6 else None
        status=('rest' if rest<1e-8 and speed<1e-10 else
                'cycle' if err is not None and err<1e-7 and ret<1e-7 else 'unresolved')
        check.append(dict(end=end,status=status,rest_error=rest,speed=speed,
                          parent_error=err,recurrence=ret))
        if status!='unresolved' and not args.check_only:break
        start=end;z0=sol.y[:,-1]
    tt=np.array(tt);zz=np.array(zz)
    distances=np.min(np.max(abs(zz[:,None,:]-targets[None,:,:]),axis=2),axis=1)
    after=tt>w[-1]
    # Descriptive local residence: first section departure beyond 1e-3.
    departures=np.where(after&(distances>1e-3))[0]
    escape=float(tt[departures[0]]) if len(departures) else None
    row=dict(label=label,a=a,status=status,checkpoints=check,
        min_section_distance=float(min(distances[after])),
        departure_time=escape,rtol=args.rtol,max_step=args.max_step)
    np.savez_compressed(out/f'{label}.npz',initial=initial,t=tt,z=zz,
        distances=distances,final=sol.y[:,-1])
    rows.append(row);(out/'trials.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(row),flush=True)
    return row
if args.check_only:
    old=json.loads((ROOT/'analysis/three_basin_bisection/tol2e-12/brackets.json').read_text())[-1]
    trial(old['lo'],'final_low')
    trial(old['hi'],'final_high')
    raise SystemExit(0)
lo,hi=-1e-4,1e-4
assert trial(lo,'endpoint_low')['status']=='rest'
assert trial(hi,'endpoint_high')['status']=='cycle'
brackets=[]
for i in range(args.iterations):
    a=(lo+hi)/2;r=trial(a,f'mid{i:02d}')
    if r['status']=='unresolved':break
    if r['status']=='rest':lo=a
    else:hi=a
    brackets.append(dict(iteration=i+1,lo=lo,hi=hi,width=hi-lo))
    (out/'brackets.json').write_text(json.dumps(brackets,indent=2))
print('DONE',lo,hi,flush=True)

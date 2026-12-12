"""Periodic shooting and full Floquet boundary audit at fixed populations.

Phase condition x_0=0; damped Newton with exact flow derivative. No relaxation
across K, so attraction to a merged state is not accepted as branch continuation.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.integrate import solve_ivp

R=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser()
ap.add_argument('--seed',type=int,required=True)
ap.add_argument('--direction',type=int,choices=[-1,1],required=True)
ap.add_argument('--step',type=float,default=.05)
ap.add_argument('--rtol',type=float,default=2e-10)
args=ap.parse_args()
O=R/f'analysis/shoot_boundaries/seed{args.seed}_dir{args.direction}_tol{args.rtol:g}'
O.mkdir(parents=True,exist_ok=True)
folder=R/f'analysis/baseline_floquet/seed{args.seed}'
base=np.load(folder/'matrices_1e-11.npz')
sizes=np.array(json.loads((folder/'results.json').read_text())[-1]['sizes'])
p=sizes/100; m=len(p); n=2*m; tol=args.rtol

def rhs(z,K):
    x,y=z[:m],z[m:]
    return np.r_[(x-x**3/3-y)/.3+K*(p@x-x),.3*(x+.7-.5*y)]
def jac(z,K):
    J=np.zeros((n,n))
    J[:m,:m]=np.diag((1-z[:m]**2)/.3-K)+K*np.ones((m,1))*p
    J[:m,m:]=-np.eye(m)/.3;J[m:,:m]=.3*np.eye(m);J[m:,m:]=-.15*np.eye(m)
    return J
def flow(w,K):
    T=w[-1]
    if not 1<T<200:return None
    def f(t,v):
        z=v[:n]
        return np.r_[rhs(z,K),(jac(z,K)@v[n:].reshape(n,n)).ravel()]
    s=solve_ivp(f,(0,T),np.r_[w[:n],np.eye(n).ravel()],method='DOP853',rtol=tol,atol=tol*.01,max_step=.08)
    if not s.success:return None
    z=s.y[:n,-1];M=s.y[n:,-1].reshape(n,n)
    res=np.r_[z-w[:n],w[0]]
    A=np.zeros((n+1,n+1));A[:n,:n]=M-np.eye(n);A[:n,-1]=rhs(z,K);A[-1,0]=1
    return res,A
def shoot(initial,K):
    w=initial.copy()
    for i in range(16):
        result=flow(w,K)
        if result is None:return None
        res,A=result; err=np.max(abs(res))
        if err<2e-9:return w
        delta=np.linalg.lstsq(A,-res,rcond=1e-12)[0]
        for scale in [1,.5,.25,.125,.0625,.03125]:
            trial=w+scale*delta
            rr=flow(trial,K)
            if rr is not None and np.max(abs(rr[0]))<err:
                w=trial;break
        else:return None
    return None
def audit(w,K,tag):
    T=w[-1]; z=w[:n]
    def f(t,v):
        z=v[:n];M=v[n:n+n*n].reshape(n,n);B=v[n+n*n:].reshape(m,2,2)
        A=np.zeros((m,2,2));A[:,0,0]=(1-z[:m]**2)/.3-K
        A[:,0,1]=-1/.3;A[:,1,0]=.3;A[:,1,1]=-.15
        return np.r_[rhs(z,K),(jac(z,K)@M).ravel(),(A@B).ravel()]
    s=solve_ivp(f,(0,T),np.r_[z,np.eye(n).ravel(),np.tile(np.eye(2),(m,1,1)).ravel()],
                method='DOP853',rtol=tol*.1,atol=tol*.001,max_step=.04,dense_output=True)
    assert s.success
    v=s.y[:,-1];M=v[n:n+n*n].reshape(n,n);B=v[n+n*n:].reshape(m,2,2)
    eig=np.linalg.eigvals(M);neut=int(np.argmin(abs(eig-1)))
    ce=np.delete(eig,neut);be=np.linalg.eigvals(B)
    cm=float(max(abs(ce)));im=np.max(abs(be),axis=1);full=max(cm,float(max(im)))
    t=np.linspace(0,T,2001);trajectory=s.sol(t)[:n];x=trajectory[:m];y=trajectory[m:]
    d=np.max(np.maximum(abs(x[:,None,:]-x[None,:,:]),abs(y[:,None,:]-y[None,:,:])),axis=2)
    dist=float(d[np.triu_indices(m,1)].min())
    ret=float(max(abs(v[:n]-z)));neutral=float(abs(eig[neut]-1))
    tangent=float(np.linalg.norm(M@rhs(z,K)-rhs(z,K))/np.linalg.norm(rhs(z,K)))
    valid=ret<1e-7 and neutral<1e-6 and tangent<1e-6 and dist>1e-4
    j=int(np.argmax(im));dom=ce[np.argmax(abs(ce))] if cm>=max(im) else be[j,np.argmax(abs(be[j]))]
    avgx2=np.trapezoid(x*x,t,axis=1)/T
    row=dict(K=float(K),period=float(T),sizes=sizes.tolist(),collective_max=cm,internal_max=im.tolist(),
             max_all=full,dominant_kind='collective' if cm>=max(im) else 'internal',
             dominant_internal_index=j if cm<max(im) else None,
             dominant_eigenvalue=[float(dom.real),float(dom.imag)],
             return_error=ret,neutral_error=neutral,tangent_error=tangent,min_pair_cycle_distance=dist,
             internal_trace_average=((1-avgx2)/.3-K-.15).tolist(),valid=bool(valid),stable=bool(valid and full<1))
    np.savez(O/f'{tag}.npz',w=w,t=t,trajectory=trajectory,monodromy=M,internal=B,
             collective_eigenvalues=eig,internal_eigenvalues=be,distances=d)
    return row

rows=[]; w=np.r_[base['orbit_start'],float(base['period'])];K=-3.
w=shoot(w,K);assert w is not None
row=audit(w,K,'base');rows.append(row);assert row['stable']
step=args.step; oldw=None;oldK=None
boundary=None
for iteration in range(160):
    target=K+args.direction*step
    if target>-.37218306 or target< -9:break
    guess=w if oldw is None else w+(w-oldw)*(target-K)/(K-oldK)
    candidate=shoot(guess,target)
    if candidate is None:
        step*=.5
        if step<.00025:
            boundary=dict(status='shooting_failed',last_K=K,failed_K=target);break
        continue
    nextrow=audit(candidate,target,f'point{len(rows):03d}')
    rows.append(nextrow);(O/'results.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(nextrow),flush=True)
    if not nextrow['valid']:
        boundary=dict(status='orbit_validation_failed',last_K=K,failed_K=target);break
    if not nextrow['stable']:
        # Refine stable/unstable bracket on the same shooting branch.
        leftK,leftw=K,w.copy();rightK,rightw=target,candidate.copy()
        while abs(rightK-leftK)>.0005:
            mid=(leftK+rightK)/2;mw=shoot((leftw+rightw)/2,mid)
            if mw is None:break
            mr=audit(mw,mid,f'point{len(rows):03d}');rows.append(mr)
            if not mr['valid']:break
            if mr['stable']:leftK,leftw=mid,mw
            else:rightK,rightw=mid,mw
        boundary=dict(status='full_floquet_crossing',stable_K=leftK,unstable_K=rightK,
                      rounded_K=round((leftK+rightK)/2,2))
        break
    oldK,oldw=K,w.copy();K,w=target,candidate
(O/'results.json').write_text(json.dumps(rows,indent=2))
(O/'summary.json').write_text(json.dumps(dict(seed=args.seed,direction=args.direction,step=args.step,rtol=tol,boundary=boundary,points=len(rows)),indent=2))
print('SUMMARY',json.dumps(boundary),flush=True)

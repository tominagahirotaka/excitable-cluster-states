"""Fixed-population 3-cluster shooting continuation and full N=100 audit.

Two independently sourced 3-group orbits; no relaxation during continuation.
Every saved point includes collective and within-group variational blocks.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse.csgraph import connected_components

ROOT=Path(__file__).resolve().parents[1]

class ThreeOrbit:
    def __init__(self,branch,tol):
        self.branch,self.tol=branch,tol
        if branch in ('A','C'):
            self.source=ROOT/'analysis/baseline_K_continuation/step0.1_n10_settle1200/seed1004_K-2.00_tol1e-11.npz'
            self.K0=-2.
        else:
            self.source=ROOT/'analysis/seven_full_audit/K-6.50_tol1e-11.npz'
            self.K0=-6.5
        d=np.load(self.source);z=d['start'];T=float(d['period']);sizes=np.array([12,13,13,19,17,15,11])
        def rhs7(t,v):
            x,y=v[:7],v[7:]
            return np.r_[(x-x**3/3-y)/.3+self.K0*(sizes@x/100-x),.3*(x+.7-.5*y)]
        s=solve_ivp(rhs7,(0,T),z,method='DOP853',rtol=2e-12,atol=2e-14,
                    max_step=.04,t_eval=np.linspace(0,T,2001))
        assert s.success
        a,b=s.y[:7],s.y[7:]
        dist=np.max(np.maximum(abs(a[:,None]-a[None,:]),abs(b[:,None]-b[None,:])),axis=2)
        count,lab=connected_components(dist<1e-6,directed=False)
        assert count==3
        self.labels=lab
        self.sizes=np.bincount(lab,weights=sizes).astype(int);self.p=self.sizes/100
        collapsed=np.array([np.average(z[j*7:(j+1)*7][lab==g],weights=sizes[lab==g]) for j in range(2) for g in range(3)])
        self.w0=np.r_[collapsed,T]
        if branch=='C':
            # A new, nearly equal population partition; solve its own equations.
            self.sizes=np.array([34,33,33]);self.p=self.sizes/100

    def rhs(self,z,k):
        x,y=z[:3],z[3:]
        return np.r_[(x-x**3/3-y)/.3+k*(self.p@x-x),.3*(x+.7-.5*y)]

    def jac(self,z,k):
        a=np.zeros((6,6));a[:3,:3]=np.diag((1-z[:3]**2)/.3-k)+k*np.ones((3,1))*self.p
        a[:3,3:]=-np.eye(3)/.3;a[3:,:3]=.3*np.eye(3);a[3:,3:]=-.15*np.eye(3)
        return a

    def flow(self,w,k):
        if not .5<w[-1]<400:return None
        def f(t,v):return np.r_[self.rhs(v[:6],k),(self.jac(v[:6],k)@v[6:].reshape(6,6)).ravel()]
        s=solve_ivp(f,(0,w[-1]),np.r_[w[:6],np.eye(6).ravel()],method='DOP853',
                    rtol=self.tol,atol=self.tol*.01,max_step=.08)
        if not s.success:return None
        res=np.r_[s.y[:6,-1]-w[:6],w[0]]
        a=np.zeros((7,7));a[:6,:6]=s.y[6:,-1].reshape(6,6)-np.eye(6)
        a[:6,6]=self.rhs(s.y[:6,-1],k);a[6,0]=1
        return res,a

    def shoot(self,w,k):
        w=w.copy()
        for _ in range(20):
            rr=self.flow(w,k)
            if rr is None:return None
            res,a=rr;err=max(abs(res))
            if err<max(2e-12,self.tol*.5):return w
            delta=np.linalg.lstsq(a,-res,rcond=1e-13)[0]
            for scale in (1,.5,.25,.125,.0625,.03125):
                trial=w+scale*delta;check=self.flow(trial,k)
                if check is not None and max(abs(check[0]))<err:w=trial;break
            else:return None
        return None

    def audit(self,w,k,path,expected_crossings=1):
        def f(t,v):
            z=v[:6];a=np.zeros((3,2,2));a[:,0,0]=(1-z[:3]**2)/.3-k
            a[:,0,1]=-1/.3;a[:,1,0]=.3;a[:,1,1]=-.15
            return np.r_[self.rhs(z,k),(self.jac(z,k)@v[6:42].reshape(6,6)).ravel(),(a@v[42:].reshape(3,2,2)).ravel()]
        s=solve_ivp(f,(0,w[-1]),np.r_[w[:6],np.eye(6).ravel(),np.tile(np.eye(2),(3,1,1)).ravel()],
                    method='DOP853',rtol=self.tol/10,atol=self.tol/1000,max_step=.03,dense_output=True)
        assert s.success
        t=np.linspace(0,w[-1],4001);z=s.sol(t)[:6]
        m=s.y[6:42,-1].reshape(6,6);b=s.y[42:,-1].reshape(3,2,2)
        ev=np.linalg.eigvals(m);neutral=np.argmin(abs(ev-1));ce=np.delete(ev,neutral);ie=np.linalg.eigvals(b)
        cm=float(max(abs(ce)));im=np.max(abs(ie),axis=1)
        dist=np.max(np.maximum(abs(z[:3,None,:]-z[None,:3,:]),abs(z[3:,None,:]-z[None,3:,:])),axis=2)
        pair=float(dist[np.triu_indices(3,1)].min());amp=float(np.ptp(z,axis=1).max())
        ret=float(max(abs(s.y[:6,-1]-w[:6])));ne=float(abs(ev[neutral]-1))
        tangent=float(np.linalg.norm(m@self.rhs(w[:6],k)-self.rhs(w[:6],k))/np.linalg.norm(self.rhs(w[:6],k)))
        cyclic=z[0,:-1];cross=int(np.sum((cyclic<0)&(np.roll(cyclic,-1)>=0)))
        valid=ret<1e-7 and ne<1e-6 and tangent<1e-6 and pair>1e-4 and amp>1e-4 and cross==expected_crossings
        pack=lambda v:[[float(x.real),float(x.imag)] for x in v]
        row=dict(K=float(k),period=float(w[-1]),sizes=self.sizes.tolist(),rtol=self.tol,
                 collective_max=cm,internal_max=im.tolist(),max_all=float(max(cm,max(im))),
                 collective_eigenvalues=pack(ev),internal_eigenvalues=[pack(v) for v in ie],
                 return_error=ret,neutral_error=ne,tangent_error=tangent,min_pair_cycle_distance=pair,
                 amplitude=amp,upward_crossings=cross,expected_crossings=int(expected_crossings),
                 valid=bool(valid),stable=bool(valid and max(cm,max(im))<1))
        np.savez(path,w=w,K=k,sizes=self.sizes,t=t,z=z,monodromy=m,internal=b,
                 collective_eigenvalues=ev,internal_eigenvalues=ie)
        return row

def main():
    p=argparse.ArgumentParser();p.add_argument('--branch',choices=['A','B','C'],default='A')
    p.add_argument('--direction',type=int,choices=[-1,1],required=True)
    p.add_argument('--rtol',type=float,default=2e-10);p.add_argument('--step',type=float,default=.1)
    p.add_argument('--kmax',type=float,default=-.37218306)
    args=p.parse_args();model=ThreeOrbit(args.branch,args.rtol)
    suffix='' if args.kmax==-.37218306 else f'_kmax{args.kmax:g}'
    out=ROOT/f'analysis/three_cluster_stability/{args.branch}_dir{args.direction}_tol{args.rtol:g}_step{args.step:g}{suffix}'
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    def audit(w,k):
        row=model.audit(w,k,out/f'point{len(rows):03d}.npz');rows.append(row)
        (out/'results.json').write_text(json.dumps(rows,indent=2))
        print(json.dumps({key:row[key] for key in ('K','period','sizes','max_all','valid','stable')}),flush=True)
        return row
    k=model.K0;w=model.shoot(model.w0,k);assert w is not None
    row=audit(w,k);assert row['stable'];oldw=None;oldk=None;step=args.step;boundary=None
    for _ in range(200):
        target=k+args.direction*step
        if target>args.kmax or target< -10:
            boundary=dict(status='range_limit',last_K=k);break
        initial=w if oldw is None else w+(w-oldw)*(target-k)/(k-oldk)
        candidate=model.shoot(initial,target)
        if candidate is None:
            step/=2
            if step<.00005:
                boundary=dict(status='shooting_failed',last_K=k,failed_K=target);break
            continue
        new=audit(candidate,target)
        if not new['valid']:
            boundary=dict(status='audit_failed',last_K=k,failed_K=target);break
        if not new['stable']:
            sk,sw,uk,uw=k,w.copy(),target,candidate.copy()
            while abs(sk-uk)>.0001:
                mk=(sk+uk)/2;mw=model.shoot((sw+uw)/2,mk)
                if mw is None:raise RuntimeError('Boundary shooting failed')
                mr=audit(mw,mk);assert mr['valid']
                if mr['stable']:sk,sw=mk,mw
                else:uk,uw=mk,mw
            boundary=dict(status='full_floquet_crossing',stable_K=sk,unstable_K=uk,width=abs(sk-uk));break
        oldk,oldw=k,w.copy();k,w=target,candidate
    summary=dict(branch=args.branch,direction=args.direction,rtol=args.rtol,step=args.step,
                 sizes=model.sizes.tolist(),source=str(model.source.relative_to(ROOT)),
                 source_labels=model.labels.tolist(),boundary=boundary,points=len(rows))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print('SUMMARY',json.dumps(summary),flush=True)

if __name__=='__main__':main()

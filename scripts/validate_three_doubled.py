"""Independent Radau + full-100 tangent tests for the unstable doubled branch."""
import json
import numpy as np
from scipy.integrate import solve_ivp
from three_cluster_stability import ROOT,ThreeOrbit

base=ROOT/'analysis/three_doubled_branch/confirmed_sign1_tol2e-12'
out=base.parent/'independent';out.mkdir(exist_ok=True)
model=ThreeOrbit('C',2e-12);q=np.load(base/'critical.npz')['direction']
rows=[]
for index in (0,2,4):
    raw=np.load(base/f'point{index:02d}.npz')
    pp=np.load(base/f'point{index:02d}_parameters.npz')
    Y=pp['Y'];z0=Y[:6];T=Y[6];k=Y[7];a=float(pp['amplitude'])
    def aug(t,v):
        z=v[:6];A=np.zeros((3,2,2));A[:,0,0]=(1-z[:3]**2)/.3-k
        A[:,0,1]=-1/.3;A[:,1,0]=.3;A[:,1,1]=-.15
        return np.r_[model.rhs(z,k),(model.jac(z,k)@v[6:42].reshape(6,6)).ravel(),
                     (A@v[42:].reshape(3,2,2)).ravel()]
    s=solve_ivp(aug,(0,T),np.r_[z0,np.eye(6).ravel(),np.tile(np.eye(2),(3,1,1)).ravel()],
                method='Radau',rtol=2e-11,atol=2e-13,max_step=.03,t_eval=[T/2,T])
    assert s.success
    mon=s.y[6:42,-1].reshape(6,6);internal=s.y[42:,-1].reshape(3,2,2)
    ev=np.linalg.eigvals(mon);neutral=np.argmin(abs(ev-1));ce=np.delete(ev,neutral)
    result=dict(index=index,amplitude_coordinate=a,K=float(k),period=float(T),
         radau_return=float(max(abs(s.y[:6,-1]-z0))),radau_neutral_error=float(abs(ev[neutral]-1)),
         radau_collective_max=float(max(abs(ce))),radau_internal_max=np.max(abs(np.linalg.eigvals(internal)),axis=1).tolist(),
         radau_half_return=float(max(abs(s.y[:6,0]-z0))),
         radau_amplitude_residual=float(abs(q@(s.y[:6,0]-z0)-a)),
         monodromy_difference=float(np.max(abs(mon-raw['monodromy']))),
         internal_difference=float(np.max(abs(internal-raw['internal']))))
    # Lift the dominant collective eigenvector into an unrestricted 100-element
    # tangent equation. No 6-dimensional Jacobian is used in this integration.
    ee,vv=np.linalg.eig(raw['monodromy']);j=np.argmax(abs(ee));mult=float(ee[j].real)
    v=vv[:,j].real
    lift=lambda u:np.r_[np.repeat(u[:3],model.sizes),np.repeat(u[3:],model.sizes)]
    zfull=lift(z0);vfull=lift(v);vfull/=np.linalg.norm(vfull)
    def full_aug(t,u):
        x,y=u[:100],u[100:200];dx,dy=u[200:300],u[300:]
        return np.r_[(x-x**3/3-y)/.3+k*(x.mean()-x),.3*(x+.7-.5*y),
                     ((1-x*x)/.3-k)*dx-dy/.3+k*dx.mean(),.3*(dx-.5*dy)]
    full=solve_ivp(full_aug,(0,T),np.r_[zfull,vfull],method='DOP853',rtol=2e-12,atol=2e-14,max_step=.03)
    assert full.success
    result.update(full100_return=float(max(abs(full.y[:200,-1]-zfull))),
                  expected_collective_multiplier=mult,
                  full100_tangent_error=float(np.linalg.norm(full.y[200:,-1]-mult*vfull)),
                  full100_tangent_gain=float(np.linalg.norm(full.y[200:,-1])))
    # The parent periodic solution at this K remains stable.
    result['parent']=model.audit(pp['parent'],k,out/f'parent_{index:02d}.npz')
    assert result['parent']['stable']
    assert result['radau_return']<1e-7 and result['radau_neutral_error']<1e-6
    assert result['radau_half_return']>1e-4 and result['radau_collective_max']>1
    assert result['full100_tangent_error']<1e-6
    np.savez(out/f'point{index:02d}.npz',radau_monodromy=mon,radau_internal=internal,
             full_final=full.y[:,-1],full_initial=np.r_[zfull,vfull])
    rows.append(result);(out/'results.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(result),flush=True)

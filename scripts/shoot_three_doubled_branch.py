"""Amplitude-constrained branch switching from C's collective flip.

Unknowns: z(6), doubled period T, K. Conditions: full return(6), x1=0,
q dot (Phi_(T/2)(z)-z)=a. Nonzero a excludes repeating the parent twice.
Uses exact variational/K sensitivity derivatives, not time relaxation.
"""
import argparse,json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from three_cluster_stability import ROOT,ThreeOrbit

parser=argparse.ArgumentParser()
parser.add_argument('--rtol',type=float,default=2e-12)
parser.add_argument('--sign',type=int,choices=[-1,1],default=1)
parser.add_argument('--label',default='confirmed')
parser.add_argument('--magnitudes',type=float,nargs='+',default=[.004,.008,.016,.032,.064,.1])
args=parser.parse_args()
model=ThreeOrbit('C',args.rtol)
O=ROOT/f'analysis/three_doubled_branch/{args.label}_sign{args.sign}_tol{args.rtol:g}'
O.mkdir(parents=True,exist_ok=True)
source=ROOT/'analysis/three_period_doubling/K-0.182_sign1_tol2e-12/parent.npz'
base=np.load(source)['w']

def parent(k):
    w=model.shoot(base,k)
    if w is None:raise RuntimeError('Parent shooting failed')
    _,j=model.flow(w,k);M=j[:6,:6]+np.eye(6)
    ev,vec=np.linalg.eig(M);i=np.argmin(abs(ev+1))
    return w,M,ev[i],vec[:,i].real

kc=brentq(lambda k:float(parent(k)[2].real+1),-.18125,-.18115234375,xtol=5e-14)
wc,M,mu,v=parent(kc)
# Poincare-section tangent direction; adding flow does not alter full return.
f=model.rhs(wc[:6],kc)
v=v-v[0]/f[0]*f;v/=np.linalg.norm(v)
if v[1]<0:v=-v
q=v.copy()
critical=dict(K=kc,period=float(wc[-1]),multiplier=float(mu.real),
              rtol=args.rtol,sizes=model.sizes.tolist(),direction=q.tolist())
(O/'critical.json').write_text(json.dumps(critical,indent=2))
np.savez(O/'critical.npz',w=wc,K=kc,monodromy=M,direction=q)
print('CRITICAL',json.dumps(critical),flush=True)

def evaluate(Y,a):
    z,T,k=Y[:6],Y[6],Y[7]
    if not 25<T<60 or not -.25<k<-.12:return None
    def aug(t,u):
        zz=u[:6];J=model.jac(zz,k)
        g=np.r_[model.p@zz[:3]-zz[:3],np.zeros(3)]
        return np.r_[model.rhs(zz,k),(J@u[6:42].reshape(6,6)).ravel(),J@u[42:]+g]
    s=solve_ivp(aug,(0,T),np.r_[z,np.eye(6).ravel(),np.zeros(6)],method='DOP853',
                rtol=args.rtol,atol=args.rtol*.01,max_step=.04,t_eval=[T/2,T])
    if not s.success:return None
    half,end=s.y[:,0],s.y[:,1]
    residual=np.r_[end[:6]-z,z[0],q@(half[:6]-z)-a]
    J=np.zeros((8,8));J[:6,:6]=end[6:42].reshape(6,6)-np.eye(6)
    J[:6,6]=model.rhs(end[:6],k);J[:6,7]=end[42:]
    J[6,0]=1
    J[7,:6]=q@(half[6:42].reshape(6,6)-np.eye(6))
    J[7,6]=q@model.rhs(half[:6],k)/2;J[7,7]=q@half[42:]
    return residual,J

def correct(Y,a):
    Y=Y.copy()
    for iteration in range(30):
        out=evaluate(Y,a)
        if out is None:return None
        r,J=out;err=max(abs(r))
        if err<max(2e-12,args.rtol*.25):return Y
        delta=np.linalg.lstsq(J,-r,rcond=1e-13)[0]
        for scale in (1,.5,.25,.125,.0625,.03125,.015625):
            new=Y+scale*delta;out=evaluate(new,a)
            if out is not None and max(abs(out[0]))<err:Y=new;break
        else:return None
    return None

rows=[];previous=None;previous_a=None;older=None;older_a=None
for magnitude in args.magnitudes:
    if magnitude<=0:raise ValueError('Amplitude magnitudes must be positive')
    a=args.sign*magnitude
    if previous is None:
        factor=a/(q@(M-np.eye(6))@v)
        initial=np.r_[wc[:6]+factor*v,2*wc[-1],kc]
    elif older is None:
        initial=previous.copy();initial[:6]=wc[:6]+(previous[:6]-wc[:6])*(a/previous_a)
        initial[-1]=kc+(previous[-1]-kc)*(a/previous_a)**2
    else:
        initial=previous+(previous-older)*(a-previous_a)/(previous_a-older_a)
    Y=correct(initial,a)
    if Y is None:
        rows.append(dict(amplitude_coordinate=a,status='shooting_failed'))
        (O/'results.json').write_text(json.dumps(rows,indent=2));break
    w=Y[:7];k=float(Y[7])
    stem=f'point{len(rows):02d}'
    row=model.audit(w,k,O/f'{stem}.npz',expected_crossings=2)
    raw=np.load(O/f'{stem}.npz');z=raw['z'];half_error=float(max(abs(z[:,2000]-z[:,0])))
    whole_half_difference=float(np.max(abs(z[:,2000:]-z[:,:2001])))
    wp,_,_,_=parent(k)
    row.update(amplitude_coordinate=a,status='audited',K_minus_Kc=k-kc,parent_period=float(wp[-1]),
               period_ratio=float(w[-1]/wp[-1]),half_return_error=half_error,
               whole_half_difference=whole_half_difference,
               amplitude_residual=float(abs(q@(z[:,2000]-z[:,0])-a)),
               primitive_doubled=bool(row['valid'] and half_error>1e-4),
               secant_quadratic_coefficient=float((k-kc)/(a*a)))
    np.savez(O/f'{stem}_parameters.npz',Y=Y,amplitude=a,projection=q,parent=wp)
    rows.append(row);(O/'results.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(row),flush=True)
    if not row['primitive_doubled']:break
    older,older_a=previous,previous_a;previous,previous_a=Y,a

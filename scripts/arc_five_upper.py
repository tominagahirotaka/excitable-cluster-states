"""Pseudo-arclength continuation through the five-cluster upper turning point."""
from pathlib import Path
import json,argparse
import numpy as np
from scipy.integrate import solve_ivp
R=Path(__file__).resolve().parents[1]
D=R/'analysis/shoot_boundaries/seed1001_dir1_tol2e-10'
ap=argparse.ArgumentParser();ap.add_argument('--ds',type=float,default=.005);aa=ap.parse_args()
O=R/('analysis/five_upper_arc' if aa.ds==.005 else f'analysis/five_upper_arc_ds{aa.ds:g}');O.mkdir(exist_ok=True)
old=json.loads((D/'results.json').read_text());n=10;m=5;p=np.array([19,25,17,23,16])/100
Y0=np.r_[np.load(D/f'point{len(old)-2:03d}.npz')['w'],old[-2]['K']]
Y1=np.r_[np.load(D/f'point{len(old)-1:03d}.npz')['w'],old[-1]['K']]
def rhs(z,K):
    x,y=z[:m],z[m:]
    return np.r_[(x-x**3/3-y)/.3+K*(p@x-x),.3*(x+.7-.5*y)]
def jac(z,K):
    J=np.zeros((n,n));J[:m,:m]=np.diag((1-z[:m]**2)/.3-K)+K*np.ones((m,1))*p
    J[:m,m:]=-np.eye(m)/.3;J[m:,:m]=.3*np.eye(m);J[m:,m:]=-.15*np.eye(m)
    return J
def evaluate(Y):
    z=Y[:n];T=Y[n];K=Y[-1]
    def aug(t,v):
        z=v[:n];J=jac(z,K);M=v[n:n+n*n].reshape(n,n);S=v[-n:]
        g=np.r_[p@z[:m]-z[:m],np.zeros(m)]
        return np.r_[rhs(z,K),(J@M).ravel(),J@S+g]
    s=solve_ivp(aug,(0,T),np.r_[z,np.eye(n).ravel(),np.zeros(n)],method='DOP853',
                rtol=2e-12,atol=2e-14,max_step=.05)
    assert s.success
    e=s.y[:,-1];M=e[n:n+n*n].reshape(n,n)
    res=np.r_[e[:n]-z,Y[0]]
    A=np.zeros((n+1,n+2));A[:n,:n]=M-np.eye(n);A[:n,n]=rhs(e[:n],K);A[:n,-1]=e[-n:];A[n,0]=1
    return res,A,M
rows=[]
for j in range(90):
    tangent=(Y1-Y0)/np.linalg.norm(Y1-Y0);pred=Y1+aa.ds*tangent;Y=pred.copy()
    for it in range(12):
        res,A,M=evaluate(Y);r=np.r_[res,(Y-pred)@tangent]
        if max(abs(r))<5e-10:break
        Y+=np.linalg.solve(np.vstack([A,tangent]),-r)
    else:raise RuntimeError('Arc Newton failure')
    eig=np.linalg.eigvals(M);ii=np.argmin(abs(eig-1));other=np.delete(eig,ii);dom=other[np.argmax(abs(other))]
    row=dict(K=float(Y[-1]),period=float(Y[n]),max_collective=float(abs(dom)),dominant=[float(dom.real),float(dom.imag)],return_error=float(max(abs(res))),neutral_error=float(abs(eig[ii]-1)))
    rows.append(row);np.savez(O/f'point{j:03d}.npz',Y=Y,monodromy=M)
    (O/'results.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
    Y0,Y1=Y1,Y
    if j>10 and row['max_collective']>1.1:break

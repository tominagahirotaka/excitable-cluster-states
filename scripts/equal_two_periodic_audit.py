"""Equal-population two-group periodic orbits: shooting + all N=100 modes.

Exploratory CSV is from src/equal_two_scan.c. Its amplitude is NOT a periodicity
or stability test. Correct candidates by shooting, independently reintegrate,
and compute the collective 4x4 and the two internal 2x2 monodromies.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis/equal_two_cluster'
E, B, G = .3, .7, .5
XS = root_scalar(lambda x: x-x**3/3-(x+B)/G, bracket=(-2, 0), xtol=1e-14).root
SWAP = np.eye(4)[[1, 0, 3, 2]]

def rhs(z, k):
    x, y = z[:2], z[2:]
    return np.r_[(x-x**3/3-y)/E+k*(x.mean()-x), E*(x+B-G*y)]

def jac(z, k):
    j = np.zeros((4, 4))
    j[:2, :2] = np.diag((1-z[:2]**2)/E-k)+k/2
    j[:2, 2:] = -np.eye(2)/E
    j[2:, :2] = E*np.eye(2)
    j[2:, 2:] = -E*G*np.eye(2)
    return j

def section(t, z):
    return z[0]-XS
section.direction = 1

def flow(w, k, tol, exchange=False):
    if not .2 < w[-1] < 500:
        return None
    def aug(t, v):
        return np.r_[rhs(v[:4], k), (jac(v[:4], k)@v[4:].reshape(4, 4)).ravel()]
    s = solve_ivp(aug, (0, w[-1]), np.r_[w[:4], np.eye(4).ravel()],
                  method='DOP853', rtol=tol, atol=tol*.01, max_step=.08)
    if not s.success:
        return None
    target = SWAP if exchange else np.eye(4)
    residual = np.r_[s.y[:4, -1]-target@w[:4], w[0]-XS]
    a = np.zeros((5, 5))
    a[:4, :4] = s.y[4:, -1].reshape(4, 4)-target
    a[:4, -1] = rhs(s.y[:4, -1], k)
    a[4, 0] = 1
    return residual, a

def shoot(w, k, tol, exchange=False):
    w = w.copy()
    for _ in range(20):
        rr = flow(w, k, tol, exchange)
        if rr is None:
            return None
        res, a = rr
        err = max(abs(res))
        if err < max(2e-12, tol*.5):
            return w
        delta = np.linalg.lstsq(a, -res, rcond=1e-13)[0]
        for scale in (1, .5, .25, .125, .0625, .03125):
            trial = w+scale*delta
            test = flow(trial, k, tol, exchange)
            if test is not None and max(abs(test[0])) < err:
                w = trial
                break
        else:
            return None
    return None

def audit(w, k, tol, stem):
    def aug(t, v):
        z = v[:4]
        mats = v[20:].reshape(2, 2, 2)
        a = np.zeros((2, 2, 2))
        a[:, 0, 0] = (1-z[:2]**2)/E-k
        a[:, 0, 1] = -1/E
        a[:, 1, 0] = E
        a[:, 1, 1] = -E*G
        return np.r_[rhs(z, k), (jac(z, k)@v[4:20].reshape(4, 4)).ravel(), (a@mats).ravel()]
    s = solve_ivp(aug, (0, w[-1]), np.r_[w[:4], np.eye(4).ravel(),
                  np.tile(np.eye(2), (2, 1, 1)).ravel()], method='DOP853',
                  rtol=tol/10, atol=tol/1000, max_step=.025, dense_output=True)
    if not s.success:
        raise RuntimeError(s.message)
    t = np.linspace(0, w[-1], 4001)
    z = s.sol(t)[:4]
    mon = s.y[4:20, -1].reshape(4, 4)
    internal = s.y[20:, -1].reshape(2, 2, 2)
    eig = np.linalg.eigvals(mon)
    j = int(np.argmin(abs(eig-1)))
    ce = np.delete(eig, j)
    ie = np.linalg.eigvals(internal)
    ret = float(max(abs(s.y[:4, -1]-w[:4])))
    neutral = float(abs(eig[j]-1))
    tangent = float(np.linalg.norm(mon@rhs(w[:4], k)-rhs(w[:4], k))/np.linalg.norm(rhs(w[:4], k)))
    half_error = float(np.max(abs(z[:, 2000:]-SWAP@z[:, :2001])))
    pair_distance = float(np.max(abs(z[[0, 2]]-z[[1, 3]])))
    amplitude = float(np.max(np.ptp(z, axis=1)))
    cm, im = float(max(abs(ce))), np.max(abs(ie), axis=1)
    valid = ret < 1e-7 and neutral < 1e-6 and tangent < 1e-6 and pair_distance > 1e-4 and amplitude > 1e-4
    # Section crossings in a full cycle distinguish a fundamental from a multiple return.
    sample = z[0, :-1]-XS
    crossing_count = int(np.count_nonzero((sample < 0) & (np.roll(sample, -1) >= 0)))
    np.savez(OUT/f'{stem}.npz', w=w, K=k, t=t, z=z, monodromy=mon,
             internal=internal, collective_eigenvalues=eig, internal_eigenvalues=ie)
    def pack(v):
        return [[float(x.real), float(x.imag)] for x in v]
    return dict(K=float(k), rtol=tol, period=float(w[-1]), return_error=ret,
                neutral_error=neutral, tangent_error=tangent, half_exchange_error=half_error,
                amplitude=amplitude, pair_cycle_distance=pair_distance,
                collective_max=cm, internal_max=im.tolist(),
                internal_exponents=(np.log(im)/w[-1]).tolist(),
                collective_eigenvalues=pack(eig), internal_eigenvalues=[pack(v) for v in ie],
                valid=bool(valid), reduced_stable=bool(valid and cm < 1),
                full_N100_stable=bool(valid and max(cm, max(im)) < 1),
                upward_crossings=crossing_count, orbit_file=f'{stem}.npz')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--K', type=float, nargs='*')
    parser.add_argument('--rtol', type=float, default=2e-10)
    parser.add_argument('--label', default='confirmed')
    args = parser.parse_args()
    data = np.genfromtxt(OUT/'exploratory_dt0.01.csv', delimiter=',', names=True)
    ks = sorted(set(data['K'])) if not args.K else args.K
    rows = []
    for k in ks:
        candidates = data[(abs(data['K']-k)<1e-8) & (data['amp_xA']>1e-3)]
        if len(candidates) == 0:
            rows.append(dict(K=float(k), status='no_oscillatory_endpoint_in_sample'))
        else:
            v = candidates[0]
            initial = np.array([v[n] for n in ('xA', 'xB', 'yA', 'yB')])
            s = solve_ivp(lambda t,z:rhs(z,k), (0,400), initial, method='DOP853',
                          rtol=args.rtol, atol=args.rtol*.01, max_step=.15, events=section)
            ev, states = s.t_events[0], s.y_events[0]
            if len(ev)<4:
                rows.append(dict(K=float(k),status='no_section_candidate',seed=int(v['seed'])))
            else:
                period = ev[-1]-ev[-2]
                initial_w = np.r_[states[-2], period/2]
                w = shoot(initial_w, k, args.rtol, exchange=True)
                if w is None:
                    rows.append(dict(K=float(k), status='half_exchange_shooting_failed',
                                     seed=int(v['seed']), candidate_period=float(period)))
                else:
                    w[-1] *= 2
                    stem = f'{args.label}_orbit_K{k:g}_tol{args.rtol:g}'
                    row = audit(w, k, args.rtol, stem)
                    row.update(status='periodic_audited' if row['valid'] else 'candidate_rejected', seed=int(v['seed']),
                               pre_shoot_return=float(max(abs(states[-1]-states[-2]))))
                    rows.append(row)
        print(json.dumps(rows[-1]), flush=True)
        suffix = 'selected' if args.K else 'all'
        (OUT/f'{args.label}_audit_{suffix}_tol{args.rtol:g}.json').write_text(json.dumps(rows, indent=2))

if __name__ == '__main__':
    main()

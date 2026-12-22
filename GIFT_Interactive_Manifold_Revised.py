#!/usr/bin/env python3
"""GIFT Interactive Manifold Laboratory -- Revised, December 2026.

From GIFT_Interactive_Manifold.py (original retained in the repository).
Papers I-V: full 2D metric, information and reinforcement flow on a periodic
square torus, with an independent Paper I linear-system comparator.

    g_t = L_V g - 2*nu*Ric + 2*nu*(1-eta)*Q + kappa*T
    Q = df tensor df + (Delta_g f - |df|_g^2)g
    f = log(sqrt(det(g))/m_coord), dm fixed between reports
    T = Cov_R(du_R) - Cov_0(du_0) (F=id; common beta).

V is a prescribed constant periodic transport; V=0 by default.
The trajectory is a separately specified local Gibbs policy, not a geodesic
solver. Optional Gamma guidance is a periodic local modeling bridge, NOT a
consequence of Paper I or V. The Euclidean linear comparator is independent.
The 3D view is a log-area diagnostic, not an isometric embedding.

Requires Python 3.10+, NumPy and Matplotlib. No SciPy required.
  python GIFT_Interactive_Manifold_Revised.py
  python GIFT_Interactive_Manifold_Revised.py --utility bump
  python GIFT_Interactive_Manifold_Revised.py --self-test
  python GIFT_Interactive_Manifold_Revised.py --snapshot preview.png
  python GIFT_Interactive_Manifold_Revised.py --csv run.csv --duration 3 --report-time 1
Research sandbox; no empirical validation or nonlinear well-posedness claim.
"""
import argparse
import csv
from collections import deque
from dataclasses import dataclass, replace
import numpy as np

TWOPI = 2*np.pi
EYE = np.eye(2)
ACTIONS = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
# Illustrative action-to-displacement map: include a stay action and nonparallel
# moves of unequal length. This allows all three independent g entries to
# affect relative costs (the old equal-length diagonal moves cancelled g11+g22).
DIRECTIONS = np.array([[0., 0.], [0., -1.], [-1., 0.], [1., 1.]])
STEP = .18
ACTION_DT = .10
EIG_MIN, EIG_MAX = .065, 14.


@dataclass
class Params:
    beta: float = 1.4
    u_p: float = 1.3
    u_s: float = 1.0
    reward: float = .9
    reward_wave: float = .15
    nu: float = .05
    eta: float = .65
    kappa: float = .15
    alpha: float = 4.
    report: float = .45
    speed: float = 1.
    vx: float = 0.
    vz: float = 0.
    r1: float = .6
    r2: float = .6
    cAB: float = -.5
    cBA: float = .7
    gamma_gain: float = .35
    utility_profile: str = 'wave'
    max_dt: float = .012
    tol: float = 2.e-4


def validate(p):
    if not all(np.isfinite(v) for k,v in vars(p).items() if k != 'utility_profile'):
        raise ValueError('All numerical parameters must be finite.')
    if p.nu < 0 or p.beta <= 0 or p.alpha < 0 or p.report < 0 or p.gamma_gain < 0:
        raise ValueError('Require D* >= 0, beta > 0, alpha/report/Gamma gain >= 0.')
    # Conservative operational range; Paper V's Fourier result only applies
    # to its unforced uniform flat torus linearization with nu > 0.
    if not 0 <= p.eta < 1.5:
        raise ValueError('This solver restricts eta to [0, 1.5).')
    if p.utility_profile not in ('wave','bump') or p.max_dt <= 0 or p.tol <= 0 or p.speed <= 0:
        raise ValueError('Invalid utility profile, timestep, tolerance or speed.')


def wrap(x):
    return (np.asarray(x)+np.pi) % TWOPI - np.pi


def softmax(u):
    e = np.exp(u-np.max(u,axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)


def bump(t, radius=2.6):
    """Smooth compactly supported periodic profile and analytic first derivative.

    B(t)=t exp(1-1/(1-(t/r)^2)) for |t|<r<pi; zero elsewhere.
    Its periodic extension is C-infinity, including the torus seam.
    """
    t = wrap(t)
    v = 1-(t/radius)**2
    safe = np.maximum(v, 1.e-12)
    w = np.where(v>0, np.exp(1-1/safe), 0.)
    return t*w, w*(1-2*t*t/(radius**2*safe**2))


def utility(x,z,p,reinforced):
    """Vectorized utilities U and covectors dU; last axes are (action,coord)."""
    i,j = ACTIONS.T
    x,z = np.broadcast_arrays(x,z)
    x,z = x[...,None],z[...,None]
    if p.utility_profile == 'wave':
        a,da,b,db = np.sin(x),np.cos(x),np.sin(z),np.cos(z)
        r,dr = np.cos(x-z),-np.sin(x-z)
    else:
        a,da = bump(x)
        b,db = bump(z)
        r,dr = bump(x-z)
    u = p.u_p*a*i+p.u_s*b*j
    ux = p.u_p*da*i+np.zeros_like(u)
    uz = p.u_s*db*j+np.zeros_like(u)
    if reinforced:
        u += (p.reward+p.reward_wave*r)*i*j
        ux += p.reward_wave*dr*i*j
        uz -= p.reward_wave*dr*i*j
    return u,np.stack((ux,uz),axis=-1)


def covariance(u,du,beta):
    prob=softmax(beta*u)
    mean=np.einsum('...a,...ai->...i',prob,du)
    centered=du-mean[...,None,:]
    return np.einsum('...a,...ai,...aj->...ij',prob,centered,centered)


def reinforcement(x,z,p):
    return covariance(*utility(x,z,p,True),p.beta)-covariance(*utility(x,z,p,False),p.beta)


def gamma_matrix(p):
    return np.array([[p.r1,p.cAB],[p.cBA,p.r2]])


def linear_diagnostics(G):
    """Exact Schur criterion (Paper I); numerical tolerance only flags boundary.

    P solves G^T P G - P = -I; no claim of contraction for a varying G.
    """
    ev = np.linalg.eigvals(G)
    rho = float(max(abs(ev)))
    tr,det = float(np.trace(G)),float(np.linalg.det(G))
    jury = min(1-det,1-tr+det,1+tr+det)>0
    P = None
    if jury and rho < 1 and 1-rho > 1.e-8:
        # Direct 4x4 solve avoids SciPy and vectorization convention ambiguity.
        basis = np.eye(4).reshape(4,2,2)
        operator = np.column_stack([(e-G.T@e@G).ravel() for e in basis])
        try:
            tmp = np.linalg.solve(operator,EYE.ravel()).reshape(2,2)
            tmp = (tmp+tmp.T)/2
            if (np.linalg.eigvalsh(tmp).min()>0 and
                np.linalg.norm(tmp-G.T@tmp@G-EYE)<1.e-7):
                P=tmp
        except np.linalg.LinAlgError:
            pass
    label = ('near unit-circle boundary' if abs(rho-1)<1.e-8 else
             ('Schur stable' if jury else 'not Schur stable'))
    return tr,det,rho,P,label


def policy(pos,g,p):
    """Local Gibbs observation model, distinct from the source-only logits.

    Gamma guidance favors a local periodic target step. sin(pos) agrees with
    pos to first order near zero but avoids a nonperiodic linear map on T^2.
    Gamma gain 0 removes this extra preference; it does not change the PDE.
    """
    u,_ = utility(*pos,p,True)
    delta = STEP*DIRECTIONS
    cost = np.einsum('ai,ij,aj->a',delta,g,delta)
    target = (gamma_matrix(p)-EYE)@np.sin(pos)
    mismatch = np.sum((DIRECTIONS-target)**2,axis=1)
    return softmax(p.beta*(u-p.alpha*cost-p.gamma_gain*mismatch))


def diff(a,k,dx):
    return (np.roll(a,-1,axis=k)-np.roll(a,1,axis=k))/(2*dx)


def diff2(a,k,l,dx):
    if k==l:
        return (np.roll(a,-1,axis=k)-2*a+np.roll(a,1,axis=k))/dx**2
    return diff(diff(a,k,dx),l,dx)


def derivatives(a,dx):
    return [diff(a,k,dx) for k in range(2)], [[diff2(a,k,l,dx) for l in range(2)] for k in range(2)]


def geometry(g,logm,dx,details=False):
    """Compute Gaussian K, Ricci, Q and area density from the full 2x2 metric.
    Spatial axes 0,1 correspond to coordinate directions x,z.
    R_ij=partial_k Gamma^k_ij - partial_j Gamma^k_ik
         + Gamma^k_kl Gamma^l_ij - Gamma^k_jl Gamma^l_ik.
    First/second derivatives use periodic centered finite differences.
    """
    if not np.isfinite(g).all() or not np.isfinite(logm).all():
        raise FloatingPointError("nonfinite metric or measure")
    if not np.allclose(g, np.swapaxes(g, -1, -2), rtol=1e-10, atol=1e-12):
        raise FloatingPointError("metric is not symmetric")
    det=np.linalg.det(g)
    if np.any(g[...,0,0]<=0) or np.any(det<=0):
        raise FloatingPointError("metric is not positive definite")
    inv=np.linalg.inv(g)
    dg,ddg=derivatives(g,dx)
    C=np.empty(g.shape[:-2]+(2,2,2))
    for l in range(2):
        for i in range(2):
            for j in range(2):
                C[...,l,i,j]=dg[i][...,j,l]+dg[j][...,i,l]-dg[l][...,i,j]
    G=.5*np.einsum('...kl,...lij->...kij',inv,C)
    dG=[]
    for a in range(2):
        dinv=-inv@dg[a]@inv
        dC=np.empty_like(C)
        for l in range(2):
            for i in range(2):
                for j in range(2):
                    dC[...,l,i,j]=ddg[a][i][...,j,l]+ddg[a][j][...,i,l]-ddg[a][l][...,i,j]
        dG.append(.5*(np.einsum('...kl,...lij->...kij',dinv,C)+np.einsum('...kl,...lij->...kij',inv,dC)))
    ric=np.zeros_like(g)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                ric[...,i,j]+=dG[k][...,k,i,j]-dG[j][...,k,i,k]
                for l in range(2):
                    ric[...,i,j]+=G[...,k,k,l]*G[...,l,i,j]-G[...,k,j,l]*G[...,l,i,k]
    K=.5*np.einsum('...ij,...ij->...',inv,ric)
    # Exactly Ric=K*g in dimension 2. Use that identity to enforce symmetry
    # and avoid discretization anisotropy in the algebraic Ricci contraction.
    ric=K[...,None,None]*g
    logarea=.5*np.log(det)
    f=logarea-logm
    df,ddf=derivatives(f,dx)
    grad=np.stack(df,axis=-1)
    hess=np.stack([np.stack(row,axis=-1) for row in ddf],axis=-2)-np.einsum('...kij,...k->...ij',G,grad)
    lap=np.einsum('...ij,...ij->...',inv,hess)
    sq=np.einsum('...i,...ij,...j->...',grad,inv,grad)
    Q=grad[..., :,None]*grad[...,None,:]+(lap-sq)[...,None,None]*g
    return (K,ric,Q,logarea,sq) if details else (K,ric,Q,logarea)


def interp(a,point,dx):
    """Periodic bilinear interpolation (convex combination preserves SPD)."""
    q=(np.asarray(point)+np.pi)/dx
    base=np.floor(q).astype(int); frac=q-base
    i,j=base%a.shape[0]; ni=(i+1)%a.shape[0]; nj=(j+1)%a.shape[1]
    s,t=frac
    return (1-s)*(1-t)*a[i,j]+s*(1-t)*a[ni,j]+(1-s)*t*a[i,nj]+s*t*a[ni,nj]


def normalize_logm(logm,dx):
    mx=np.max(logm)
    return logm-(mx+np.log(np.exp(logm-mx).sum()*dx*dx))


def field_rate(g, logm, dx, p, T, geo=None):
    """Paper V with constant V. Upwind discretization for g_t=+V grad g."""
    K,R,Q,area = geometry(g,logm,dx) if geo is None else geo[:4]
    rate = -2*p.nu*R+2*p.nu*(1-p.eta)*Q+p.kappa*T
    for axis,v in enumerate((p.vx,p.vz)):
        if v>0:
            rate += v*(np.roll(g,-1,axis=axis)-g)/dx
        elif v<0:
            rate += v*(g-np.roll(g,1,axis=axis))/dx
    return (rate+np.swapaxes(rate,-1,-2))/2


def admissible(g):
    if not np.isfinite(g).all():
        return False
    eig=np.linalg.eigvalsh(g)
    return bool(eig.min()>EIG_MIN and eig.max()<EIG_MAX)


class Lab:
    def __init__(self,n=40,seed=8):
        if n<12:
            raise ValueError('Grid requires at least 12 points per axis.')
        self.n,self.seed=n,seed
        self.dx=TWOPI/n
        self.axis=-np.pi+self.dx*np.arange(n)
        self.x,self.z=np.meshgrid(self.axis,self.axis,indexing='ij')
        self.reset()

    def reset(self):
        self.g=np.broadcast_to(EYE,(self.n,self.n,2,2)).copy()
        self.logm=normalize_logm(.30*(np.cos(self.x)+np.cos(self.z)),self.dx)
        self.pos=np.array([-.65,-.40])
        self.linear_pos=np.array([1.5,-.8])
        self.linear_path=deque([self.linear_pos.copy()],maxlen=250)
        self.linear_overflow=False
        self.time=0.
        self.action_index=1
        self.path=deque([self.pos.copy()],maxlen=500)
        self.history=deque(maxlen=2000)
        self.rng=np.random.default_rng(self.seed)
        self.failure=''
        self.last_dt=0.
        self.reports=0
        self.rejected=0
        self.arc=0.
        self.event_rate=0.
        self.event_curvature=0.
        self.event_time=None
        self.action_prob=np.ones(4)/4
        self.record()

    @property
    def next_action(self):
        return self.action_index*ACTION_DT

    def record(self):
        g=interp(self.g,self.pos,self.dx)
        self.history.append((self.time,g[0,0],g[0,1],g[1,1]))

    def apply_report(self,p):
        """Power update on dm at fixed g; no instantaneous state or g kick.

        Event diagnostics use the full metric rate difference lambda*(Q+-Q-)
        and a centered directional derivative of the discretized K at g.
        This is more general than substituting the flat Gaussian example.
        """
        validate(p)
        _,_,old_Q,_=geometry(self.g,self.logm,self.dx)
        phi=p.report*(np.cos(self.x-self.pos[0])+np.cos(self.z-self.pos[1]))
        new_m=normalize_logm(self.logm+phi,self.dx)
        _,_,new_Q,_=geometry(self.g,new_m,self.dx)
        h=2*p.nu*(1-p.eta)*(new_Q-old_Q)
        self.event_rate=float(np.max(np.linalg.norm(h,axis=(-2,-1))))
        if self.event_rate==0:
            self.event_curvature=0.
        else:
            lo=float(np.linalg.eigvalsh(self.g).min())
            eps=min(1.e-4,.01*lo/self.event_rate)
            km=geometry(self.g-eps*h,new_m,self.dx)[0]
            kp=geometry(self.g+eps*h,new_m,self.dx)[0]
            self.event_curvature=float(np.max(np.abs(kp-km))/(2*eps))
        self.logm=new_m
        self.event_time=self.time
        self.reports+=1

    def trajectory_step(self,p):
        g=interp(self.g,self.pos,self.dx)
        self.action_prob=policy(self.pos,g,p)
        action=self.rng.choice(4,p=self.action_prob)
        delta=STEP*DIRECTIONS[action]
        mid=interp(self.g,wrap(self.pos+delta/2),self.dx)
        self.arc+=float(np.sqrt(delta@mid@delta))
        self.pos=wrap(self.pos+delta)
        self.path.append(self.pos.copy())
        # Independent, exact Euclidean linear recurrence for frozen/current G.
        # No noise or saturation masquerading as linear stability.
        if not self.linear_overflow:
            candidate=gamma_matrix(p)@self.linear_pos
            if not np.isfinite(candidate).all() or np.linalg.norm(candidate)>1.e4:
                self.linear_overflow=True
            else:
                self.linear_pos=candidate
                self.linear_path.append(candidate.copy())

    def substep(self,p,requested,T=None):
        """Adaptive explicit trapezoidal (Heun) with Euler error estimate.

        Bounds and CFL are numerical safeguards, not a PDE existence proof.
        Reject both unsafe predictors and corrections; never clip eigenvalues.
        """
        if T is None:
            T=reinforcement(self.x,self.z,p)
        rate=field_rate(self.g,self.logm,self.dx,p,T)
        lo=float(np.linalg.eigvalsh(self.g).min())
        coeff=p.nu*(1+2*abs(1-p.eta))
        use_dt=min(requested,p.max_dt,
                   .055*self.dx**2*lo/max(coeff,1.e-12),
                   .4*self.dx/max(abs(p.vx)+abs(p.vz),1.e-12),
                   .035*lo/max(float(np.max(np.linalg.norm(rate,axis=(-2,-1)))),1.e-12))
        for _ in range(18):
            if use_dt<1.e-12:
                break
            predictor=self.g+use_dt*rate
            if admissible(predictor):
                second=field_rate(predictor,self.logm,self.dx,p,T)
                candidate=self.g+.5*use_dt*(rate+second)
                error=float(np.max(np.linalg.norm(candidate-predictor,axis=(-2,-1))))/lo
                if error<=p.tol and admissible(candidate):
                    self.g=candidate
                    self.time+=use_dt
                    self.last_dt=use_dt
                    if abs(self.time-self.next_action)<1.e-9:
                        self.trajectory_step(p)
                        self.action_index+=1
                    self.record()
                    return use_dt
                if np.isfinite(error) and error>p.tol:
                    use_dt*=max(.1,min(.5,.8*np.sqrt(p.tol/error)))
                else:
                    use_dt*=.5
            else:
                use_dt*=.5
            self.rejected+=1
        self.failure='Metric or local error safety limit reached; reset or reduce forcing.'
        return 0.

    def advance(self,p,duration=.06):
        if self.failure:
            return
        validate(p)
        T=reinforcement(self.x,self.z,p)
        end=self.time+duration
        for _ in range(600):
            remaining=end-self.time
            if remaining<1.e-10:
                return
            # Align accepted PDE steps exactly with the discrete action clock.
            requested=min(p.max_dt,remaining,self.next_action-self.time)
            if not self.substep(p,requested,T):
                return
        self.failure='Step budget exceeded; paused without clipping the metric.'

    def visible_path(self,area):
        """Split the curve across chart seams; draw every segment above surface."""
        pts=np.asarray(self.path)
        out=[]
        for k,pt in enumerate(pts):
            if k and np.any(np.abs(pt-pts[k-1])>np.pi):
                out.append([np.nan,np.nan,np.nan])
            out.append([*pt,float(interp(area,pt,self.dx))])
        return np.asarray(out)

    def diagnostics(self,p):
        geo=geometry(self.g,self.logm,self.dx,details=True)
        K,R,Q,area,sq=geo
        T=reinforcement(self.x,self.z,p)
        rate=field_rate(self.g,self.logm,self.dx,p,T,geo)
        inv=np.linalg.inv(self.g)
        mass=np.exp(self.logm)*self.dx**2
        avg=lambda u: float(np.sum(mass*u))
        trace=lambda h: np.einsum('...ij,...ij->...',inv,h)
        H=avg(area-self.logm)
        I=avg(sq)
        divV=p.vx*diff(area,0,self.dx)+p.vz*diff(area,1,self.dx)
        budget=avg(divV)-p.nu*avg(2*K)+p.nu*(1-p.eta)*I+.5*p.kappa*avg(trace(T))
        direct=.5*avg(trace(rate))
        Kint=float(np.sum(K*np.exp(area))*self.dx**2)
        return dict(K=K,Q=Q,T=T,area=area,H=H,I=I,
                    entropy_rate=direct,entropy_budget=budget,
                    entropy_residual=direct-budget,traceQ_residual=avg(trace(Q))-I,
                    gb_residual=Kint,mass=float(mass.sum()),
                    min_eig=float(np.linalg.eigvalsh(self.g).min()))


def self_test():
    p=Params()
    lab=Lab(40)
    uniform=normalize_logm(np.zeros((lab.n,lab.n)),lab.dx)
    K,R,Q,_=geometry(lab.g,uniform,lab.dx)
    assert max(np.max(abs(K)),np.max(abs(Q)),np.max(abs(R)))<1.e-12

    # Independently known conformal metric K=-exp(-2u) Delta u.
    errors=[]
    for n in (32,64):
        L=Lab(n)
        u=.12*np.cos(L.x)+.08*np.sin(L.z)
        K=geometry(np.exp(2*u)[...,None,None]*EYE,L.logm,L.dx)[0]
        errors.append(float(np.max(abs(K-np.exp(-2*u)*u))))
    assert errors[1]<.35*errors[0] and errors[1]<.003,errors

    # Paper V f=cos(x)+const on flat torus.
    _,_,Q,_=geometry(lab.g,normalize_logm(-np.cos(lab.x),lab.dx),lab.dx)
    assert abs(Q[lab.n//2,lab.n//2,1,1]+1)<.01

    # Paper II affine four-action exact example, beta=1,d=log(4).
    u=np.array([0.,0.,0.,np.log(4)])
    assert np.allclose(covariance(u,ACTIONS,1),np.array([[10.,3.],[3.,10.]])/49)
    assert np.allclose(covariance(np.zeros(4),ACTIONS,1),EYE/4)
    for prof in ('wave','bump'):
        pp=replace(p,utility_profile=prof)
        assert np.max(abs(reinforcement(lab.x,lab.z,replace(pp,reward=0,reward_wave=0))))<1.e-14
        for reinforced in (False,True):
            x,z=.31,-.83
            U,dU=utility(x,z,pp,reinforced)
            h=1.e-5
            num=np.stack(((utility(x+h,z,pp,reinforced)[0]-utility(x-h,z,pp,reinforced)[0])/(2*h),
                          (utility(x,z+h,pp,reinforced)[0]-utility(x,z-h,pp,reinforced)[0])/(2*h)),axis=-1)
            assert np.max(abs(dU-num))<1.e-7
            for shift in ((TWOPI,0),(0,TWOPI)):
                W,dW=utility(x+shift[0],z+shift[1],pp,reinforced)
                assert np.allclose(U,W,atol=1.e-12) and np.allclose(dU,dW,atol=1.e-12)

    # Paper I exact discrete Lyapunov equation and Jury criterion.
    G=gamma_matrix(p)
    tr,det,rho,P,label=linear_diagnostics(G)
    assert P is not None and rho<1 and np.linalg.norm(G.T@P@G-P+EYE)<1.e-10
    assert linear_diagnostics(1.1*EYE)[3] is None
    assert linear_diagnostics(EYE)[3] is None
    # All three unique metric entries now change relative probabilities.
    pos=np.array([.2,-.4])
    base=policy(pos,EYE,p)
    for E in (np.diag([1.,0.]),np.diag([0.,1.]),np.array([[0.,.5],[.5,0.]])):
        assert np.max(abs(policy(pos,EYE+.5*E,p)-base))>1.e-5
    assert np.allclose(policy(pos,EYE,replace(p,gamma_gain=0,r1=-.8)),
                       policy(pos,EYE,replace(p,gamma_gain=0,r1=.8)))
    assert not np.allclose(policy(pos,EYE,replace(p,r1=-.8)),
                           policy(pos,EYE,replace(p,r1=.8)))

    # Paper V report is fixed-g exactly; the coefficient zero closes its channel.
    for eta in (.5,1.):
        L=Lab(24)
        q=replace(p,kappa=0,eta=eta)
        before=L.g.copy()
        L.apply_report(q)
        assert np.array_equal(L.g,before)
        assert abs(np.exp(L.logm).sum()*L.dx**2-1)<1.e-12
        if eta==1:
            assert L.event_rate==L.event_curvature==0
        else:
            assert L.event_rate>0 and L.event_curvature>0
        L.advance(q,.3)
        assert not L.failure
        if eta==1:
            assert np.array_equal(L.g,before)
        else:
            assert np.max(abs(L.g-before))>1.e-5

    # Prescribed constant transport alone: spatially constant g remains fixed.
    L=Lab(24)
    L.advance(replace(p,nu=0,kappa=0,vx=.2,vz=-.2),.2)
    assert np.array_equal(L.g,np.broadcast_to(EYE,L.g.shape))
    # Manufactured constant transport verifies the sign of the Lie derivative.
    A=Lab(40); A.g[...,0,0]=1+.1*np.cos(A.x)
    A.advance(replace(p,nu=0,kappa=0,vx=.3),.25)
    assert not A.failure
    assert np.max(abs(A.g[...,0,0]-(1+.1*np.cos(A.x+.075))))<.001
    # Flat + uniform + no reinforcement is stationary.
    L.logm=normalize_logm(np.zeros((L.n,L.n)),L.dx)
    L.advance(replace(p,kappa=0),.2)
    assert np.array_equal(L.g,np.broadcast_to(EYE,L.g.shape))

    # Temporal convergence at a fixed grid against a finer integration.
    results=[]
    for dt in (.025,.0125,.00625,.003125):
        L=Lab(24)
        L.advance(replace(p,nu=.03,max_dt=dt,tol=1.),.3)
        assert not L.failure
        results.append(L.g.copy())
    e1=np.max(abs(results[0]-results[-1]))
    e2=np.max(abs(results[1]-results[-1]))
    assert e2<.45*e1,(e1,e2)

    # Default flow and schedule, SPD, entropy and quadrature checks.
    L=Lab(40)
    for _ in range(50):
        L.advance(p,.06)
    assert not L.failure,L.failure
    assert abs(L.time-3)<1.e-8 and L.action_index==31
    assert len(L.path)==31 and np.isfinite(L.g).all() and admissible(L.g)
    diag=L.diagnostics(p)
    assert abs(diag['mass']-1)<1.e-12
    assert abs(diag['traceQ_residual'])<.005,diag['traceQ_residual']
    assert abs(diag['gb_residual'])<.05,diag['gb_residual']
    assert abs(diag['entropy_residual'])<.001,diag['entropy_residual']
    # Ensure the comparator follows the exact recurrence.
    assert np.allclose(L.linear_pos,np.linalg.matrix_power(G,30)@np.array([1.5,-.8]))
    print('PASS: Paper I Jury/Stein, Paper II covariance, utility derivatives/periodicity,')
    print('      Paper III/V Ricci and Q, report continuity/cancellation, all g policy')
    print('      components, constant transport, SPD, clock, entropy/trace checks.')
    print('Spatial curvature errors N=32,64:',errors)
    print('Temporal errors dt=.025,.0125 versus .003125:',e1,e2)
    print('Default t=%.2f min_eig=%.6f max|K|=%.6f path=%d rejected=%d' %
          (L.time,diag['min_eig'],np.max(abs(diag['K'])),len(L.path),L.rejected))
    print('Entropy budget residual=%+.3g, integral traceQ-I=%+.3g, integral K dV=%+.3g' %
          (diag['entropy_residual'],diag['traceQ_residual'],diag['gb_residual']))


def simulate(lab,p,duration,report_time=None,writer=None):
    """Headless fixed-parameter experiment; report at an exact requested time."""
    def emit():
        d=lab.diagnostics(p)
        g=interp(lab.g,lab.pos,lab.dx)
        row=dict(t=lab.time,IP=lab.pos[0],IS=lab.pos[1],g11=g[0,0],g12=g[0,1],
                 g22=g[1,1],K=interp(d['K'],lab.pos,lab.dx),
                 Kmax=float(np.max(abs(d['K']))),min_eig=d['min_eig'],
                 entropy=d['H'],spatial_fisher=d['I'],entropy_rate=d['entropy_rate'],
                 entropy_budget=d['entropy_budget'],entropy_residual=d['entropy_residual'],
                 traceQ_residual=d['traceQ_residual'],gauss_bonnet_residual=d['gb_residual'],
                 mass=d['mass'],reports=lab.reports,report_metric_rate=lab.event_rate,
                 report_curvature_rate=lab.event_curvature,arc=lab.arc,
                 linear_A=lab.linear_pos[0],linear_B=lab.linear_pos[1],
                 linear_overflow=lab.linear_overflow,rejected=lab.rejected)
        row.update({f'p{a:02b}':v for a,v in enumerate(policy(lab.pos,g,p))})
        row.update(grid=lab.n,seed=lab.seed,**{'param_'+k:v for k,v in vars(p).items()})
        if writer is not None:
            if lab.time==0 and lab.reports==0:
                writer.writerow(list(row))
            writer.writerow(list(row.values()))
        return row
    row=emit()
    event_done=report_time is None
    while lab.time<duration-1.e-9 and not lab.failure:
        if not event_done and abs(lab.time-report_time)<1.e-9:
            lab.apply_report(p)
            event_done=True
            row=emit()
        end=min(duration,lab.time+.1)
        if not event_done:
            end=min(end,report_time)
        lab.advance(p,end-lab.time)
        row=emit()
    if not event_done and not lab.failure and abs(lab.time-report_time)<1.e-9:
        lab.apply_report(p)
        row=emit()
    if lab.failure:
        raise RuntimeError(lab.failure)
    return row


def make_app(n,seed,p,snapshot=None,duration=3.,report_time=None):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider,Button,RadioButtons
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Polygon,Ellipse
    from matplotlib import colors
    lab=Lab(n,seed)
    plt.rcParams.update({'font.size':9,'axes.titlesize':11,'axes.labelsize':9,
                         'figure.facecolor':'#f4f7fa','axes.facecolor':'white'})
    fig=plt.figure(figsize=(18,10))
    fig.suptitle('GIFT | Interaction geometry laboratory',x=.025,y=.977,ha='left',
                 fontsize=22,fontweight='bold',color='#142d43')
    fig.text(.025,.932,'Revised • Papers I–V • evolving metric + independent linear comparator',
             fontsize=11,color='#476477')
    ax3=fig.add_axes([.01,.565,.30,.34],projection='3d',computed_zorder=False)
    ax3.view_init(elev=32,azim=-60)
    ax3.set_title('Metric volume (height) and K (color)')
    ax3.set_xlabel('I_P'); ax3.set_ylabel('I_S'); ax3.set_zlabel('log area',labelpad=2)
    ax3.set_xlim(-np.pi,np.pi); ax3.set_ylim(-np.pi,np.pi)
    axk=fig.add_axes([.325,.590,.18,.295]); axm=fig.add_axes([.565,.590,.17,.295])
    extent=(-np.pi-lab.dx/2,np.pi+lab.dx/2,-np.pi-lab.dx/2,np.pi+lab.dx/2)
    im=axk.imshow(np.zeros((n+1,n+1)),extent=extent,origin='lower',cmap='coolwarm')
    bm=axm.imshow(np.zeros((n+1,n+1)),extent=extent,origin='lower',cmap='magma')
    fig.colorbar(im,cax=fig.add_axes([.506,.615,.008,.245]))
    fig.colorbar(bm,cax=fig.add_axes([.737,.615,.008,.245]))
    for ax,title in ((axk,'Gaussian curvature K'),(axm,'Belief density dm / dx dz')):
        ax.set_title(title);ax.set_xlabel('I_P',labelpad=1);ax.set_ylabel('I_S',labelpad=1)
        ax.set_xlim(-np.pi,np.pi);ax.set_ylim(-np.pi,np.pi)
    trail,=axk.plot([],[],color='#172a40',lw=1.7,zorder=4)
    dot,=axk.plot([],[],'o',color='#ffd35a',mec='#172a40',ms=6,zorder=5)
    axp=fig.add_axes([.045,.285,.19,.235]); axp.set_title('Paper I: linear phase plane')
    axp.set_xlabel('state A'); axp.set_ylabel('state B');axp.set_aspect('equal')
    axp.grid(alpha=.18)
    grid=np.linspace(-2.5,2.5,9); xx,yy=np.meshgrid(grid,grid)
    initial=(gamma_matrix(p)-EYE)@np.stack((xx.ravel(),yy.ravel()))
    quiv=axp.quiver(xx,yy,initial[0].reshape(xx.shape),initial[1].reshape(yy.shape),
                     color='#99a6b2',angles='xy',scale_units='xy',scale=4.5,
                     pivot='mid',width=.004,alpha=.7)
    pline,=axp.plot([],[],color='#245e9b',lw=1.3)
    pdot,=axp.plot([],[],'o',color='#d44b45',ms=5)
    ell=Ellipse((0,0),1,1,fill=False,ls='--',ec='#1b8669',lw=1.4);axp.add_patch(ell)
    axj=fig.add_axes([.275,.285,.16,.235]);axj.set_title('Jury region (strict interior)')
    axj.add_patch(Polygon([[-2,1],[2,1],[0,-1]],fc='#d7ece2',ec='#1b8669',alpha=.8))
    trr=np.linspace(-2,2,100);axj.plot(trr,trr**2/4,'k--',lw=.7,alpha=.6)
    jdot,=axj.plot([],[],'o',color='#d44b45',ms=7)
    axj.set_xlabel('tr Γ');axj.set_ylabel('det Γ');axj.grid(alpha=.15)
    axh=fig.add_axes([.485,.285,.26,.235]);axh.set_title('Metric on field trajectory')
    axh.set_xlabel('model time');axh.grid(alpha=.2)
    histlines=[axh.plot([],[],label=name,lw=1.6,color=co)[0] for name,co in
               zip(('g11','g12','g22'),('#196da7','#d96c4f','#16866b'))]
    axh.legend(ncols=3,loc='best',fontsize=8)
    fig.text(.04,.235,'Metric components (shared scale)',fontweight='bold',color='#142d43')
    maps=[]
    for i,name in enumerate(('g11','g12','g22')):
        ax=fig.add_axes([.04+.115*i,.057,.102,.145])
        maps.append(ax.imshow(np.zeros((n+1,n+1)),extent=extent,origin='lower',
                              cmap='viridis',vmin=-.1,vmax=1.1))
        ax.set_title(name,fontsize=10);ax.set_xticks([]);ax.set_yticks([])
        ax.set_xlim(-np.pi,np.pi);ax.set_ylim(-np.pi,np.pi)
    fig.colorbar(maps[0],cax=fig.add_axes([.377,.062,.007,.13]))
    stats=fig.text(.415,.232,'',va='top',fontsize=9,family='monospace',color='#142d43')
    status=fig.text(.025,.014,'',fontsize=9,color='#476477')
    fig.text(.78,.892,'LIVE PARAMETERS',fontweight='bold',fontsize=12,color='#142d43')
    settings=[
        ('beta','beta',.1,5),('u_p','Utility input',0,3),('u_s','Utility response',0,3),
        ('reward','Joint reward',-3,3),('reward_wave','Spatial reward',-1.5,1.5),
        ('nu','D*',0,.4),('eta','eta (b/a)',0,1.45),('kappa','kappa',-1.5,1.5),
        ('alpha','Metric cost',0,40),('report','Report weight',0,2),
        ('r1','Inertia A',-1,1),('r2','Inertia B',-1,1),
        ('cAB','B to A',-1.5,1.5),('cBA','A to B',-1.5,1.5),
        ('gamma_gain','Gamma guidance',0,2),('vx','V input',-.5,.5),
        ('vz','V response',-.5,.5),('speed','Speed',.25,2),
    ]
    sliders={}
    # Two short columns with labels above to avoid overlapping long slider labels.
    for i,(key,label,low,high) in enumerate(settings):
        col=i//9;row=i%9
        left=.78+.107*col;y=.838-.064*row
        fig.text(left,y+.022,label,fontsize=8,color='#142d43')
        sax=fig.add_axes([left,y,.073,.016])
        # Explicit CLI settings may be outside the normal interactive range.
        value=getattr(p,key)
        sl=Slider(sax,'',min(low,value),max(high,value),valinit=value,valfmt='%1.2f',color='#35869c')
        sl.valtext.set_fontsize(7);sliders[key]=sl
        sl.on_changed(lambda v,key=key:setattr(p,key,float(v)))
    fig.text(.78,.293,'Utility profile',fontsize=9,fontweight='bold',color='#142d43')
    radio=RadioButtons(fig.add_axes([.78,.212,.183,.068]),('wave','bump'),
                       active=0 if p.utility_profile=='wave' else 1)
    radio.on_clicked(lambda name:setattr(p,'utility_profile',name))
    pause=Button(fig.add_axes([.78,.157,.089,.038]),'Pause')
    reset=Button(fig.add_axes([.878,.157,.089,.038]),'Reset')
    report=Button(fig.add_axes([.78,.107,.187,.038]),'Apply belief report',color='#d0e9dd')
    fig.text(.78,.086,'Report updates measure, not state.',fontsize=8,color='#476477')
    fig.text(.78,.065,'Gamma guidance = 0: independent policy.',fontsize=8,color='#476477')
    fig.text(.78,.044,'V is prescribed; not inferred from Gamma.',fontsize=8,color='#476477')
    state=dict(paused=False,surface=None,line3=None,dot3=None)

    def draw():
        d=lab.diagnostics(p);K,area=d['K'],d['area']
        pad=lambda a:np.pad(a,((0,1),(0,1)),mode='wrap')
        scale=max(.02,float(np.max(abs(K))))
        im.set_data(pad(K).T);im.set_clim(-scale,scale)
        density=np.exp(lab.logm);bm.set_data(pad(density).T)
        bm.set_clim(0,max(float(density.max()),1.e-8))
        path=lab.visible_path(area)
        trail.set_data(path[:,0],path[:,1]);dot.set_data([lab.pos[0]],[lab.pos[1]])
        axis=np.r_[lab.axis,np.pi];X,Z=np.meshgrid(axis,axis,indexing='ij')
        for key in ('surface','line3','dot3'):
            if state[key] is not None:state[key].remove()
        area_scale=max(.06,float(np.max(abs(area)))*1.1)
        lift=.035*area_scale+.003
        state['surface']=ax3.plot_surface(X,Z,pad(area),facecolors=plt.cm.coolwarm(
            colors.Normalize(-scale,scale)(pad(K))),rstride=2,cstride=2,linewidth=0,
            shade=False,alpha=.85,zorder=1)
        # Fixed zorder and visible offset are display devices, not intrinsic coordinates.
        state['line3'],=ax3.plot(path[:,0],path[:,1],path[:,2]+lift,color='#142d43',lw=2,zorder=10)
        state['dot3'],=ax3.plot([lab.pos[0]],[lab.pos[1]],[interp(area,lab.pos,lab.dx)+lift*1.4],
                               'o',color='#ffd35a',mec='#142d43',ms=6,zorder=11)
        ax3.set_zlim(-area_scale,area_scale+lift*2)
        G=gamma_matrix(p);tr,det,rho,P,label=linear_diagnostics(G)
        H=np.asarray(lab.linear_path)
        bound=max(2.5,1.1*float(np.max(abs(H))))
        axp.set_xlim(-bound,bound);axp.set_ylim(-bound,bound)
        v=(G-EYE)@np.stack((xx.ravel(),yy.ravel()))
        quiv.set_UVC(v[0].reshape(xx.shape),v[1].reshape(yy.shape))
        pline.set_data(H[:,0],H[:,1]);pdot.set_data([lab.linear_pos[0]],[lab.linear_pos[1]])
        if P is not None:
            w,e=np.linalg.eigh(P);level=float(lab.linear_pos@P@lab.linear_pos)
            ell.set_width(2*np.sqrt(level/w[0]));ell.set_height(2*np.sqrt(level/w[1]))
            ell.set_angle(np.degrees(np.arctan2(e[1,0],e[0,0])));ell.set_visible(True)
        else:ell.set_visible(False)
        jdot.set_data([tr],[det]);axj.set_xlim(min(-2.4,tr-.2),max(2.4,tr+.2))
        axj.set_ylim(min(-1.4,det-.2),max(1.4,det+.2))
        h=np.asarray(lab.history)
        for j,line in enumerate(histlines):line.set_data(h[:,0],h[:,j+1])
        axh.set_xlim(max(0,lab.time-8),max(1,lab.time+.05))
        recent=h[h[:,0]>=max(0,lab.time-8),1:]
        low,high=float(recent.min()),float(recent.max());margin=max(.06,(high-low)*.1)
        axh.set_ylim(low-margin,high+margin)
        mats=[lab.g[...,0,0],lab.g[...,0,1],lab.g[...,1,1]]
        lo=min(float(a.min()) for a in mats);hi=max(float(a.max()) for a in mats)
        for img,a in zip(maps,mats):
            img.set_data(pad(a).T);img.set_clim(lo,max(hi,lo+.01))
        gl=interp(lab.g,lab.pos,lab.dx);prob=policy(lab.pos,gl,p)
        stats.set_text(f't={lab.time:6.2f}  dt={lab.last_dt:.4f}  min eig={d["min_eig"]:.4f}\n'
                       f'K(state)={interp(K,lab.pos,lab.dx):+.4f}  arc~{lab.arc:.3f}  rho={rho:.3f}\n'
                       f'{label}'+(' | comparator stopped at safety bound' if lab.linear_overflow else '')+'\n'
                       f'H={d["H"]:.4f}  I={d["I"]:.4f}  dH/dt={d["entropy_rate"]:+.4f}\n'
                       f'Entropy residual={d["entropy_residual"]:+.2e}  ∫K dV={d["gb_residual"]:+.2e}\n'
                       f'Reports={lab.reports}  max||Δg_t||={lab.event_rate:.3g}\n'
                       f'max|ΔK_t|~{lab.event_curvature:.3g}  flat q={3-2*p.eta:.2f}\n'
                       f'Policy p(00,01,10,11): '+ ' '.join(f'{v:.2f}' for v in prob))
        status.set_text(lab.failure or ('PAUSED' if state['paused'] else
                        'RUNNING | unconstrained metric rate with SPD/error rejection; torus diagnostic surface, not an embedding.'))
        status.set_color('#b32424' if lab.failure else '#476477')
        fig.canvas.draw_idle()

    def on_pause(_):
        state['paused']=not state['paused']
        pause.label.set_text('Resume' if state['paused'] else 'Pause')
        fig.canvas.draw_idle()
    def on_reset(_):
        lab.reset();state['paused']=False;pause.label.set_text('Pause');draw()
    def on_report(_):
        lab.apply_report(p);draw()
    pause.on_clicked(on_pause);reset.on_clicked(on_reset);report.on_clicked(on_report)
    def animate(_):
        if not state['paused'] and not lab.failure:
            lab.advance(p,.05*p.speed)
        draw()
    if snapshot:
        simulate(lab,p,duration,report_time)
        draw();fig.savefig(snapshot,dpi=125);plt.close(fig)
        print('Saved',snapshot)
    else:
        draw()
        anim=FuncAnimation(fig,animate,interval=100,cache_frame_data=False)
        fig._gift_refs=(anim,sliders,radio,pause,reset,report)
        plt.show()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid',type=int,default=40,help='periodic grid 24-80')
    parser.add_argument('--seed',type=int,default=8)
    parser.add_argument('--self-test',action='store_true')
    out=parser.add_mutually_exclusive_group()
    out.add_argument('--snapshot',help='headless PNG')
    out.add_argument('--csv',help='headless CSV time series')
    parser.add_argument('--duration',type=float,default=3.,help='headless run duration')
    parser.add_argument('--report-time',type=float,help='headless event time')
    parser.add_argument('--utility',choices=('wave','bump'),default='wave')
    for key in ('eta','nu','kappa','reward','gamma_gain','max_dt','vx','vz'):
        parser.add_argument('--'+key.replace('_','-'),type=float,default=getattr(Params(),key))
    args=parser.parse_args()
    if args.self_test:
        self_test();return
    if not 24<=args.grid<=80:
        parser.error('--grid must be 24-80')
    if not np.isfinite(args.duration) or args.duration<=0:
        parser.error('--duration must be finite and > 0')
    if args.report_time is not None and (not np.isfinite(args.report_time) or
                                          not 0<=args.report_time<=args.duration):
        parser.error('--report-time must be within the run')
    if args.report_time is not None and not (args.csv or args.snapshot):
        parser.error('--report-time is for headless runs; use the GUI report button otherwise')
    p=Params(utility_profile=args.utility,**{key:getattr(args,key) for key in
              ('eta','nu','kappa','reward','gamma_gain','max_dt','vx','vz')})
    try:
        validate(p)
    except ValueError as exc:
        parser.error(str(exc))
    if args.csv:
        with open(args.csv,'w',newline='',encoding='utf-8') as f:
            row=simulate(Lab(args.grid,args.seed),p,args.duration,args.report_time,csv.writer(f))
        print('Saved',args.csv,'t=',row['t'],'min eig=',row['min_eig'])
    else:
        if args.snapshot:
            import matplotlib
            matplotlib.use('Agg')
        make_app(args.grid,args.seed,p,args.snapshot,args.duration,args.report_time)


if __name__=='__main__':
    main()

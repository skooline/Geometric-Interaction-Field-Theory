#!/usr/bin/env python3
"""GIFT Papers II & V — animated, finite-difference laboratory.

Run: python GIFT_Interactive_Manifold.py
Tests: python GIFT_Interactive_Manifold.py --self-test
Preview: python GIFT_Interactive_Manifold.py --snapshot preview.png

Numerical model (periodic 2-torus, V=0):
    g_t = -2*nu*Ric(g) + 2*nu*(1-eta)*Q(g,m) + kappa*T
    Q = df⊗df + (Delta_g f - |df|_g^2)*g, f=log(sqrt(det g)/m_coord)
    T=Cov_R(du_R)-Cov_0(du_0), F=id, common beta.
Metric is evolved without eigenvalue clipping. Adaptive explicit stepping
rejects unsafe updates and pauses instead of hiding loss of definiteness.
Not a nonlinear well-posedness proof or empirical model.
"""
import argparse
from dataclasses import dataclass, replace
from collections import deque
import numpy as np

TWOPI = 2*np.pi
ACTIONS = np.array([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
DIRECTIONS = 2*ACTIONS-1
DIRECTIONS /= np.sqrt(2)
EYE = np.eye(2)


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
    alpha: float = 4.0
    report: float = .45
    speed: float = 1.0


def softmax(u):
    e=np.exp(u-np.max(u,axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)


def utility(x,z,p,reinforced):
    """Periodic analogue of Paper II four actions, with analytic covectors du."""
    i,j=ACTIONS.T
    x,z=np.asarray(x)[...,None],np.asarray(z)[...,None]
    u=p.u_p*np.sin(x)*i+p.u_s*np.sin(z)*j
    ux=p.u_p*np.cos(x)*i+np.zeros_like(u)
    uz=p.u_s*np.cos(z)*j+np.zeros_like(u)
    if reinforced:
        u=u+(p.reward+p.reward_wave*np.cos(x-z))*i*j
        ux=ux-p.reward_wave*np.sin(x-z)*i*j
        uz=uz+p.reward_wave*np.sin(x-z)*i*j
    return u,np.stack((ux,uz),axis=-1)


def covariance(u,du,beta):
    prob=softmax(beta*u)
    mean=np.einsum('...a,...ai->...i',prob,du)
    centered=du-mean[...,None,:]
    return np.einsum('...a,...ai,...aj->...ij',prob,centered,centered)


def reinforcement(x,z,p):
    return covariance(*utility(x,z,p,True),p.beta)-covariance(*utility(x,z,p,False),p.beta)


def diff(a,k,dx):
    return (np.roll(a,-1,axis=k)-np.roll(a,1,axis=k))/(2*dx)


def diff2(a,k,l,dx):
    if k==l:
        return (np.roll(a,-1,axis=k)-2*a+np.roll(a,1,axis=k))/dx**2
    return diff(diff(a,k,dx),l,dx)


def derivatives(a,dx):
    return [diff(a,k,dx) for k in range(2)], [[diff2(a,k,l,dx) for l in range(2)] for k in range(2)]


def geometry(g,logm,dx):
    """Compute Gaussian K, Ricci, Q and area density from the full 2x2 metric.
    Spatial axes 0,1 correspond to coordinate directions x,z.
    R_ij=partial_k Gamma^k_ij - partial_j Gamma^k_ik
         + Gamma^k_kl Gamma^l_ij - Gamma^k_jl Gamma^l_ik.
    First/second derivatives use periodic centered finite differences.
    """
    inv=np.linalg.inv(g)
    det=np.linalg.det(g)
    if np.any(det<=0): raise FloatingPointError('nonpositive determinant')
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
    return K,ric,Q,logarea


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


class Lab:
    def __init__(self,n=40,seed=8):
        self.n,self.seed=n,seed
        self.dx=TWOPI/n
        self.axis=-np.pi+self.dx*np.arange(n)
        self.x,self.z=np.meshgrid(self.axis,self.axis,indexing='ij')
        self.reset()

    def reset(self):
        self.g=np.broadcast_to(EYE,(self.n,self.n,2,2)).copy()
        self.logm=normalize_logm(.30*(np.cos(self.x)+np.cos(self.z)),self.dx)
        self.pos=np.array([-.65,-.40])
        self.time=0.; self.next_action=.10
        self.path=deque([self.pos.copy()],maxlen=500)
        self.history=deque(maxlen=800)
        self.rng=np.random.default_rng(self.seed)
        self.failure=''; self.last_dt=0.; self.reports=0
        self.action_prob=np.ones(4)/4
        self.record()

    def record(self):
        g=interp(self.g,self.pos,self.dx)
        self.history.append((self.time,g[0,0],g[0,1],g[1,1]))

    def apply_report(self,p):
        # At event g is held fixed; only m is updated, then frozen again.
        self.logm=normalize_logm(self.logm+p.report*(np.cos(self.x-self.pos[0])+np.cos(self.z-self.pos[1])),self.dx)
        self.reports+=1

    def trajectory_step(self,p):
        # Extra decision/observation rule (not implied by the metric equation).
        # Candidate local displacements; squared distance approximated by
        # delta^T g delta. This policy is distinct from the source-only logits.
        g=interp(self.g,self.pos,self.dx)
        u,_=utility(*self.pos,p,True)
        delta=.22*DIRECTIONS
        cost=np.einsum('ai,ij,aj->a',delta,g,delta)
        self.action_prob=softmax(p.beta*(u-p.alpha*cost))
        action=self.rng.choice(4,p=self.action_prob)
        self.pos=(self.pos+delta[action]+np.pi)%TWOPI-np.pi
        self.path.append(self.pos.copy())

    def substep(self,p,requested=.012):
        K,ric,Q,area=geometry(self.g,self.logm,self.dx)
        T=reinforcement(self.x,self.z,p)
        rate=-2*p.nu*ric+2*p.nu*(1-p.eta)*Q+p.kappa*T
        eig=np.linalg.eigvalsh(self.g)
        lo=float(eig.min())
        # Conservative heuristic CFL + bound on relative update, not a theorem.
        coefficient=p.nu*(1+2*abs(1-p.eta))
        dt=min(requested,.055*self.dx**2*lo/max(coefficient,1.e-8))
        maxrate=float(np.max(np.linalg.norm(rate,axis=(-2,-1))))
        dt=min(dt,.035*lo/max(maxrate,1.e-12))
        for _ in range(12):
            candidate=self.g+dt*rate
            if np.isfinite(candidate).all():
                e=np.linalg.eigvalsh(candidate)
                if e.min()>.065 and e.max()<14:
                    self.g=candidate
                    self.time+=dt; self.last_dt=dt
                    while self.time>=self.next_action:
                        self.trajectory_step(p); self.next_action+=.10
                    self.record()
                    return dt
            dt*=.5
        self.failure='Metric safety limit reached. Reset or reduce forcing.'
        return 0.

    def advance(self,p,duration=.06):
        if self.failure:return
        end=self.time+duration
        for _ in range(100):
            if end-self.time<1.e-8:
                self.record();return
            if not self.substep(p,min(.012,end-self.time)): return
        self.failure='Step budget exceeded; paused rather than clipping metric.'

    def visible_path(self,area):
        pts=np.asarray(self.path)
        new=[]
        for k,pt in enumerate(pts):
            if k and np.any(np.abs(pt-pts[k-1])>np.pi):
                new.append([np.nan,np.nan,np.nan])
            new.append([*pt,float(interp(area,pt,self.dx))+.015])
        return np.array(new)


def self_test():
    # Flat metric with uniform m: Ricci, Q vanish.
    L=Lab(40); unif=normalize_logm(np.zeros((L.n,L.n)),L.dx)
    K,R,Q,_=geometry(L.g,unif,L.dx)
    assert np.max(np.abs(K))<1e-12 and np.max(np.abs(Q))<1e-12
    # Paper V periodic check: f=cos(x)+const, Q_22=-cos x-sin^2 x.
    logm=normalize_logm(-np.cos(L.x),L.dx)
    _,_,Q,_=geometry(L.g,logm,L.dx)
    i=L.n//2
    assert abs(Q[i,i,1,1]+1)<.01
    # Curvature test for conformal metric g=e^(2u) I:
    # exact K=-e^(-2u) Delta u, u=.12cos(x)+.08sin(z).
    errors=[]
    for n in (32,64):
        l=Lab(n); u=.12*np.cos(l.x)+.08*np.sin(l.z)
        g=np.exp(2*u)[...,None,None]*EYE
        K,*_=geometry(g,l.logm,l.dx)
        exact=np.exp(-2*u)*u
        errors.append(float(np.max(np.abs(K-exact))))
    assert errors[1]<errors[0]*.35 and errors[1]<.003, errors
    p=Params()
    assert np.max(np.abs(reinforcement(L.x,L.z,replace(p,reward=0,reward_wave=0))))<1e-14
    before=L.g.copy(); L.apply_report(p)
    assert np.array_equal(L.g,before)
    assert abs(np.exp(L.logm).sum()*L.dx**2-1)<1e-12
    # Run default from reset (nontrivial curvature, SPD and live path).
    L.reset()
    for _ in range(50):L.advance(p,.06)
    assert not L.failure,L.failure
    assert np.linalg.eigvalsh(L.g).min()>.065
    assert len(L.path)>20 and abs(L.time-3)<1e-5
    K,_,_,_=geometry(L.g,L.logm,L.dx)
    assert np.max(abs(K))>1e-4 and np.all(np.isfinite(K))
    print('PASS: flat solution, Paper V Q, conformal curvature convergence, covariance, normalized report, SPD evolution.')
    print('Conformal curvature max errors N=32,64:',errors)
    print('Default t=%.2f min eigenvalue=%.5f max |K|=%.5f path points=%d'%(L.time,np.linalg.eigvalsh(L.g).min(),np.max(abs(K)),len(L.path)))


def make_app(n,seed,snapshot=None):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider,Button
    from matplotlib.animation import FuncAnimation
    from matplotlib import colors,cm
    lab=Lab(n,seed); p=Params()
    plt.rcParams.update({'font.size':9,'axes.titlesize':11,'axes.labelsize':9,'figure.facecolor':'#f4f7fa','axes.facecolor':'#ffffff'})
    fig=plt.figure(figsize=(15.5,9.2))
    fig.suptitle('GIFT | Interactive field & stochastic trajectory',x=.04,y=.975,ha='left',fontsize=21,fontweight='bold',color='#142d43')
    fig.text(.04,.925,'Paper V metric flow  •  periodic 2D chart  •  Paper II covariance source  •  local Gibbs decision rule',color='#4a5c70',fontsize=11)
    ax3=fig.add_axes([.025,.47,.43,.43],projection='3d')
    ax3.view_init(elev=31,azim=-61)
    ax3.set_title('Geometry: log area distortion (height), K (color)')
    ax3.set_xlabel('I_P'); ax3.set_ylabel('I_S'); ax3.set_zlabel('log sqrt(det g)')
    axk=fig.add_axes([.46,.51,.255,.37])
    axk.set_title('Gaussian curvature K & state trajectory')
    axk.set_xlabel('I_P'); axk.set_ylabel('I_S'); axk.set_xlim(-np.pi,np.pi);axk.set_ylim(-np.pi,np.pi)
    extent=(-np.pi-lab.dx/2,np.pi+lab.dx/2,-np.pi-lab.dx/2,np.pi+lab.dx/2)
    im=axk.imshow(np.zeros((n+1,n+1)),extent=extent,origin='lower',cmap='coolwarm',vmin=-.1,vmax=.1,interpolation='bilinear',aspect='equal')
    cb=fig.colorbar(im,cax=fig.add_axes([.718,.52,.009,.35])); cb.set_label('K',labelpad=2)
    line2,=axk.plot([],[],color='#132b42',lw=1.55,alpha=.85)
    dot2,=axk.plot([],[],'o',ms=7,color='#ffcf55',mec='#132b42',mew=1.3)
    axh=fig.add_axes([.07,.09,.36,.30])
    axh.set_title('Metric components sampled along the trajectory',loc='left')
    axh.set_xlabel('model time'); axh.set_ylabel('metric coefficient'); axh.grid(alpha=.2)
    histlines=[axh.plot([],[],label=s,color=c,lw=1.7)[0] for s,c in zip(('g11','g12','g22'),('#2677af','#de7855','#26866f'))]
    axh.legend(ncols=3,loc='upper left')
    fig.text(.465,.426,'Metric tensor field (same color scale per frame)',fontsize=11,fontweight='bold',color='#142d43')
    metric_images=[]
    for ix,name in enumerate(('g11','g12','g22')):
        ax=fig.add_axes([.459+.091*ix,.237,.081,.151])
        obj=ax.imshow(np.zeros((n+1,n+1)),origin='lower',extent=extent,cmap='viridis',vmin=-.1,vmax=1.1,interpolation='bilinear')
        ax.set_title(name,fontsize=10); ax.set_xticks([]);ax.set_yticks([]);ax.set_xlim(-np.pi,np.pi);ax.set_ylim(-np.pi,np.pi)
        metric_images.append(obj)
    metric_cb=fig.colorbar(metric_images[0],cax=fig.add_axes([.732,.24,.009,.145]))
    stats=fig.text(.459,.193,'',fontsize=9,family='monospace',va='top',color='#142d43')
    info=fig.text(.04,.015,'',fontsize=9,color='#4a5c70')
    sliders={}
    settings=[
        ('beta','beta (choice)',.1,5,p.beta),
        ('u_p','U: input',0,3,p.u_p),('u_s','U: response',0,3,p.u_s),
        ('reward','joint reward',-3,3,p.reward),('reward_wave','reward spatial',-1.5,1.5,p.reward_wave),
        ('nu','D*',0,.4,p.nu),('eta','eta',0,1.45,p.eta),('kappa','kappa',-1.5,1.5,p.kappa),
        ('alpha','distance cost',0,40,p.alpha),('report','report weight',0,1.5,p.report),
        ('speed','speed',.25,2,p.speed)]
    fig.text(.79,.905,'LIVE PARAMETERS',fontsize=12,fontweight='bold',color='#142d43')
    for k,(key,label,low,high,val) in enumerate(settings):
        y=.861-k*.057
        ax=fig.add_axes([.846,y,.115,.024])
        sl=Slider(ax,label,low,high,valinit=val,valfmt='%1.2f',color='#35869c')
        sl.label.set_fontsize(9);sl.valtext.set_fontsize(8)
        sliders[key]=sl
        sl.on_changed(lambda value,key=key:setattr(p,key,float(value)))
    pause=Button(fig.add_axes([.792,.168,.085,.044]),'Pause',color='#e1eaf0',hovercolor='#c1dce8')
    reset=Button(fig.add_axes([.884,.168,.087,.044]),'Reset field',color='#e1eaf0',hovercolor='#c1dce8')
    report=Button(fig.add_axes([.792,.108,.179,.044]),'Apply belief report',color='#d0e9dd',hovercolor='#b6dcc8')
    fig.text(.79,.075,'Report reweights fixed m at\nthe current state; g stays continuous.',fontsize=8,color='#4b6070')
    state={'paused':False,'surface':None,'line3':None,'dot3':None}
    def on_pause(_):
        state['paused']=not state['paused'];pause.label.set_text('Resume' if state['paused'] else 'Pause')
        fig.canvas.draw_idle()
    def on_reset(_):
        lab.reset();state['paused']=False;pause.label.set_text('Pause');draw()
    def on_report(_):
        lab.apply_report(p);draw()
    pause.on_clicked(on_pause);reset.on_clicked(on_reset);report.on_clicked(on_report)

    def draw():
        K,_,Q,area=geometry(lab.g,lab.logm,lab.dx)
        pth=lab.visible_path(area)
        pad=lambda a:np.pad(a,((0,1),(0,1)),mode='wrap')
        scale=max(.04,float(np.max(np.abs(K))))
        im.set_clim(-scale,scale); im.set_data(pad(K).T)
        line2.set_data(pth[:,0],pth[:,1]); dot2.set_data([lab.pos[0]],[lab.pos[1]])
        # Add periodic edge for 3D rendering; no artificial missing strip.
        axis=np.r_[lab.axis,np.pi]; X,Z=np.meshgrid(axis,axis,indexing='ij')
        for key in ('surface','line3','dot3'):
            if state[key] is not None:state[key].remove()
        state['surface']=ax3.plot_surface(X,Z,pad(area),facecolors=cm.coolwarm(colors.Normalize(-scale,scale)(pad(K))),rstride=2,cstride=2,linewidth=0,antialiased=True,shade=False,alpha=.90)
        state['line3'],=ax3.plot(pth[:,0],pth[:,1],pth[:,2],color='#132b42',lw=2.2,zorder=5)
        state['dot3'],=ax3.plot([lab.pos[0]],[lab.pos[1]],[float(interp(area,lab.pos,lab.dx))+.03],'o',color='#ffcf55',mec='#132b42',ms=7,zorder=6)
        maxarea=max(.12,float(np.max(np.abs(area)))*1.1)
        ax3.set_zlim(-maxarea,maxarea);ax3.set_xlim(-np.pi,np.pi);ax3.set_ylim(-np.pi,np.pi)
        gl=interp(lab.g,lab.pos,lab.dx)
        mats=[lab.g[...,0,0],lab.g[...,0,1],lab.g[...,1,1]]
        vmin=min(float(a.min()) for a in mats);vmax=max(float(a.max()) for a in mats)
        if vmax-vmin<.01:vmax=vmin+.01
        for obj,a in zip(metric_images,mats):obj.set_data(pad(a).T);obj.set_clim(vmin,vmax)
        h=np.array(lab.history)
        for j,line in enumerate(histlines):line.set_data(h[:,0],h[:,j+1])
        axh.set_xlim(max(0,lab.time-12),max(1,lab.time+.05))
        recent=h[h[:,0]>=max(0,lab.time-12),1:]
        low,high=float(recent.min()),float(recent.max());margin=max(.08,(high-low)*.08)
        axh.set_ylim(low-margin,high+margin)
        T=reinforcement(*lab.pos,p)
        localQ=interp(Q,lab.pos,lab.dx)
        gi=np.linalg.inv(gl)
        tn=lambda A:np.sqrt(max(0,float(np.trace(gi@A@gi@A))))
        localu,_=utility(*lab.pos,p,True)
        delta=.22*DIRECTIONS
        cost=np.einsum('ai,ij,aj->a',delta,gl,delta)
        prob=softmax(p.beta*(localu-p.alpha*cost))
        stats.set_text(f't = {lab.time:6.2f}  dt = {lab.last_dt:.4f}\n'
                       f'g = [{gl[0,0]:7.3f} {gl[0,1]:7.3f}]\n'
                       f'    [{gl[1,0]:7.3f} {gl[1,1]:7.3f}]\n'
                       f'K = {interp(K,lab.pos,lab.dx):+.4f}    det = {np.linalg.det(gl):.3f}\n'
                       f'||Q|| = {tn(localQ):.3f}   ||T|| = {tn(T):.3f}\n'
                       f'min eig(g) = {np.linalg.eigvalsh(lab.g).min():.3f}  reports={lab.reports}\n'
                       f'p(00,01,10,11) = {prob[0]:.2f} {prob[1]:.2f} {prob[2]:.2f} {prob[3]:.2f}')
        info.set_text(lab.failure or ('PAUSED — adjust parameters or apply a report.' if state['paused'] else 'RUNNING — full metric finite differences; no eigenvalue clipping. Path is redrawn on the current diagnostic surface (not an isometric embedding).'))
        info.set_color('#b32424' if lab.failure else '#4a5c70')
        fig.canvas.draw_idle()

    def animate(_):
        if not state['paused'] and not lab.failure:
            lab.advance(p,.055*p.speed)
        draw()
    if snapshot:
        for _ in range(50): lab.advance(p,.06)
        draw();fig.savefig(snapshot,dpi=135);plt.close(fig)
        print('Saved',snapshot)
    else:
        draw()
        anim=FuncAnimation(fig,animate,interval=80,cache_frame_data=False)
        # Keep all widget/animation references alive until window closes.
        fig._gift_refs=(anim,sliders,pause,reset,report)
        plt.show()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid',type=int,default=40,help='periodic grid size (24–80; larger can be slower)')
    parser.add_argument('--seed',type=int,default=8)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--snapshot',help='render a PNG headlessly instead of opening a GUI')
    args=parser.parse_args()
    if args.self_test:self_test();return
    if not 24<=args.grid<=80:parser.error('--grid must be within 24–80')
    if args.snapshot:
        import matplotlib
        matplotlib.use('Agg')
    make_app(args.grid,args.seed,args.snapshot)
if __name__=='__main__':main()

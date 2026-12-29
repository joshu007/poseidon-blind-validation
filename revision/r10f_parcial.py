# -*- coding: utf-8 -*-
"""Prueba sintetica del protocolo de validacion (Monte Carlo con verdad conocida).
Modelos 1D de 4 pozos con estadisticas de los pozos reales (Sigma, autocorrelacion, baja frecuencia); stacks sinteticos con ruido;
protocolo completo: LOO (ondiculas, Sigma, LFM), busqueda de desplazamiento, nulo de trazas no relacionadas con la misma libertad, puntaje relativo.
Uso: python r10b_protocolo_sintetico.py ESCENARIO NTRIALS"""
import os, sys, numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.linalg import toeplitz, cholesky, solve
R=os.path.dirname(os.path.abspath(__file__)); SIG=np.load(f'{R}/r10_sigma.npy')
esc=sys.argv[1]; NT=int(sys.argv[2]); SEED=int(sys.argv[3]); NN=300
cfg=dict(A=dict(n=138,true=(15,25,35),nr=1.0,info=True),
         B=dict(n=138,true=(15,25,35),nr=1.0,info=False),
         C=dict(n=138,true=(5,5,5),nr=1.0,info=True),
         D=dict(n=46,true=(15,25,35),nr=1.0,info=True),
         E=dict(n=138,true=(15,25,35),nr=0.3,info=True),
         F=dict(n=138,true=(5,20,45),nr=1.0,info=True),
         B0=dict(n=138,true=(15,25,35),nr=1.0,info=False,noshift=True),
         B2=dict(n=138,true=(15,25,35),nr=1.0,info='lf'),
         G=dict(n=138,true=(15,25,35),nr=(1.5,1.5,0.9),info=True),
         H=dict(n=138,true=(15,25,35),nr=(1.5,1.5,0.9),info=True,real=True),
         HB=dict(n=138,true=(15,25,35),nr=(1.5,1.5,0.9),info=False,real=True))[esc]
n=cfg['n']; pad=20; N=n+2*pad; K2=0.307; ASS=(15,25,35); NW=31; hw=15
tt=np.arange(-hw,hw+1)*0.004; ric=(1-2*(np.pi*22*tt)**2)*np.exp(-(np.pi*22*tt)**2)
def coef(th):
    th=np.deg2rad(th); return 0.5*(1+np.tan(th)**2),-4*K2*np.sin(th)**2,-0.5*np.tan(th)**2+2*K2*np.sin(th)**2
Dm=np.eye(N)-np.eye(N,k=-1); Dm[0,0]=0
def convm(w):
    W=np.zeros((N,N))
    for j,wj in enumerate(w):
        k=j-hw; W+=wj*np.eye(N,k=-k)
    return W
def Gop(ws,angs):
    return np.vstack([np.hstack([c*(0.5*convm(w)@Dm) for c in coef(th)]) for w,th in zip(ws,angs)])
from scipy.signal import hilbert
def rot(w,deg): return np.cos(np.deg2rad(deg))*w-np.sin(np.deg2rad(deg))*np.imag(hilbert(w))
Gtrue=Gop([ric]*3,cfg['true'])
sd_c=np.array([0.14,0.18,0.05]); sd_d=np.array([0.04,0.05,0.02]); off=np.array([0.046,0.08,0.026])
corr=SIG/np.outer(np.sqrt(np.diag(SIG)),np.sqrt(np.diag(SIG))); Lc=cholesky(corr,lower=True)
Ct=toeplitz(np.exp(-np.arange(N)*4.0/6.0)); Lt=cholesky(Ct+1e-9*np.eye(N),lower=True); Ls=cholesky(SIG,lower=True)
def smooth_field(rng,sd):
    z=uniform_filter1d(rng.standard_normal((3,N+60)),30,axis=1)[:,30:-30]; z=(Lc@z); z/=z.std(1,keepdims=True); return z*sd[:,None]
def residual(rng):
    return Ls@(rng.standard_normal((3,N))@Lt.T)
def tierra(rng,comun):
    return comun+smooth_field(rng,sd_d)+(off*rng.standard_normal(3))[:,None]+residual(rng)
def datos(rng,m,G_=None,lag=0):
    s=(Gtrue if G_ is None else G_)@np.roll(m,lag,axis=1).ravel(); out=[]
    for k in range(3):
        sk=s[k*N:(k+1)*N]; e=np.convolve(rng.standard_normal(N+60),ric,'same')[30:-30]; nr=cfg['nr'][k] if isinstance(cfg['nr'],tuple) else cfg['nr']; out.append(sk+nr*sk.std()/e.std()*e)
    return np.concatenate(out)
sm=lambda x: uniform_filter1d(x,30,axis=-1,mode='nearest')
uf3=lambda x: uniform_filter1d(x,3,axis=-1)
c=slice(pad,pad+n)
def wavelet_ls(train_m,train_d,th,k):
    a,b,cc_=coef(th); A=np.zeros((NW,NW)); y=np.zeros(NW); res=[]
    for m,d in zip(train_m,train_d):
        r=0.5*Dm@(a*m[0]+b*m[1]+cc_*m[2]); M=np.stack([np.roll(r,j-hw) for j in range(NW)],1)[c]; A+=M.T@M; y+=M.T@d[k*N:(k+1)*N][c]
    tap=np.hanning(NW+2)[1:-1]; w=solve(A+0.1*np.trace(A)/NW*np.diag(1/tap**2),y)
    for m,d in zip(train_m,train_d):
        r=0.5*Dm@(a*m[0]+b*m[1]+cc_*m[2]); res.append(d[k*N:(k+1)*N][c]-np.convolve(r,w,'same')[c])
    return w,np.var(np.concatenate(res))
def corr_rows(X,y):
    X=X-X.mean(-1,keepdims=True); y=y-y.mean(); return (X@y)/np.sqrt((X*X).sum(-1)*(y@y)+1e-30)
def fold(rng,wells,dat,b,diag):
    T=[q for q in range(4) if q!=b]; tm=[wells[q] for q in T]; td=[dat[q] for q in T]
    ws=[];sig=[]
    for k,th in enumerate(ASS): w,s2=wavelet_ls(tm,td,th,k); ws.append(w); sig.append(s2)
    G=Gop(ws,ASS); m0=np.mean([sm(m) for m in tm],0)
    S=np.cov(np.concatenate([(m-sm(m))[:,c] for m in tm],1))
    if diag: S=np.diag(np.diag(S))
    Cm=np.kron(S,toeplitz(np.exp(-np.arange(N)*4.0/12))); Ce=np.diag(np.repeat(sig,N))
    Kg=Cm@G.T@np.linalg.inv(G@Cm@G.T+Ce); m0v=m0.ravel()
    logb=wells[b]; shifts=range(0,1) if cfg.get('noshift') else range(-4,5)
    syn=np.stack([G@np.roll(logb,k,axis=1).ravel() for k in shifts])          # (9,3N)
    def evaluar(Dset):                                                          # Dset (M,3N)
        sc=np.stack([[corr_rows(Dset[:,j*N:(j+1)*N][:,c], syn[s][j*N:(j+1)*N][c]) for j in range(3)] for s in range(len(shifts))]).mean(1)  # (9,M)
        kb=np.argmax(sc,0); Mh=m0v+(Kg@(Dset-(G@m0v)).T).T; out=np.zeros((len(Dset),6))
        for s,k in enumerate(shifts):
            ii=np.where(kb==s)[0]
            if not len(ii): continue
            L=uf3(np.roll(logb,k,axis=1)); P,Sv=L[0,c]-m0[0,c],L[1,c]-m0[1,c]
            mp=Mh[ii][:,0:N][:,c]-m0[0,c]; ms=Mh[ii][:,N:2*N][:,c]-m0[1,c]
            out[ii,0]=corr_rows(mp,P); out[ii,1]=corr_rows(ms,Sv); out[ii,2]=corr_rows(mp-ms,P-Sv)
            out[ii,3]=corr_rows(Mh[ii][:,0:N][:,c],L[0,c]); out[ii,4]=np.corrcoef(m0[0,c],L[0,c])[0,1]
            Pc=P-P.mean(); Sr=Sv-Sv.mean(); Sr=Sr-(Sr@Pc)/(Pc@Pc)*Pc; msc=ms-ms.mean(1,keepdims=True); msr=msc-np.outer(msc@Pc/(Pc@Pc),Pc); out[ii,5]=corr_rows(msr,Sr)
        return out
    real=evaluar(dat[b][None,:])[0]
    comun=wells['comun']; Gx=wells.get('G'); nul=evaluar(np.stack([datos(rng,tierra(rng,comun),Gx,int(rng.integers(-2,3)) if cfg.get('real') else 0) for _ in range(NN)]))
    p=(1+(nul>=real).sum(0))/(NN+1)
    return real,p
rng=np.random.default_rng(1000*SEED+sum(map(ord,esc))); RES=[]
for tr in range(NT):
    comun=np.stack([np.linspace(-1,1,N)*rng.normal(0,0.05)+v for v in smooth_field(rng,sd_c)])
    lisos={q:comun+smooth_field(rng,sd_d)+(off*rng.standard_normal(3))[:,None] for q in range(4)}
    wells={q:lisos[q]+residual(rng) for q in range(4)}; wells['comun']=comun
    Gx=Gop([rot(ric,rng.uniform(-30,30)) for _ in range(3)],cfg['true']) if cfg.get('real') else None; wells['G']=Gx
    lag=lambda: int(rng.integers(-2,3)) if cfg.get('real') else 0
    dat={q:datos(rng,wells[q],Gx,lag()) for q in range(4)}
    for b in range(4):
        if cfg['info']=='lf': dat_b=dict(dat); dat_b[b]=datos(rng,lisos[b]+residual(rng))
        elif not cfg['info']: dat_b=dict(dat); dat_b[b]=datos(rng,tierra(rng,comun),Gx,lag())
        else: dat_b=dat
        r,p=fold(rng,wells,dat_b,b,False); r2,p2=(r*np.nan,p*np.nan)
        RES.append(np.concatenate([r,p,r2,p2]))
RES=np.array(RES); np.save(f'{R}/r10p_{esc}_{SEED}.npy',RES)
rej=lambda col: np.nanmean(RES[:,col]<=0.05)
print('PARTIAL rejection %.3f mean %.2f'%(np.nanmean(RES[:,11]<=0.05),np.nanmean(RES[:,5])))
print(f'escenario {esc} {cfg} | pruebas {len(RES)}')
print(f'  rechazo p<=0.05: relZp {rej(5):.2f} relZs {rej(6):.2f} relVpVs {rej(7):.2f} | medias rel {np.nanmean(RES[:,0]):.2f} {np.nanmean(RES[:,1]):.2f} {np.nanmean(RES[:,2]):.2f} | abs inv {np.nanmean(RES[:,3]):.2f} LFM {np.nanmean(RES[:,4]):.2f}')
if esc in ('A','C','H'): print(f'  Sigma diagonal: rechazo relZp {rej(15):.2f} relZs {rej(16):.2f} relVpVs {rej(17):.2f} | medias rel {np.nanmean(RES[:,10]):.2f} {np.nanmean(RES[:,11]):.2f} {np.nanmean(RES[:,12]):.2f}')

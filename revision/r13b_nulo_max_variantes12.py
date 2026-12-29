# -*- coding: utf-8 -*-
"""Revision 2: validacion de area con busqueda de desplazamiento identica para el pozo y para 2000 trazas nulas;
Sigma diagonal en el area; reduccion de varianza posterior para varios juegos de angulos; kappa^2."""
import os, sys, numpy as np
from scipy.signal import butter, filtfilt
from scipy.stats import t as tdist
R=os.path.dirname(os.path.abspath(__file__)); IA=os.path.join(os.path.dirname(R),'inversion_area'); os.chdir(IA)
src=open('a5_inversion_area.py').read().split('# ---------------- validacion LOO')[0]
src=src.replace('uniform_filter1d(np.where((t>=lo)&(t<=hi),a,b),30)','uniform_filter1d(np.where((t>=lo)&(t<=hi),a,b),LFW)').replace('m_all=lfm(names,None)','m_all=lfm(names,None,LFW*4)').replace('mp=lfm([p],None)','mp=lfm([p],None,LFW*4)').replace("return Gm.astype(np.float32),K.astype(np.float32)","return Gm.astype(np.float32),K.astype(np.float32),Cm").replace('4.0/12','4.0/LCOR').replace('C3=np.cov(np.concatenate(resid).T)','C3=np.cov(np.concatenate(resid).T); C3=np.diag(np.diag(C3)) if DIAG else C3').replace('Ce=np.diag(','Ce=NF*np.diag(')
src_diag=src.replace("C3=np.cov(np.concatenate(resid).T)","C3=np.diag(np.diag(np.cov(np.concatenate(resid).T)))")
LCOR=12.0; NF=1.0; DIAG=False; SHW=4; LFW=30
exec(src); calib_full=calibrar
exec(src_diag[src_diag.index('def calibrar'):src_diag.index('def lfm_pozos')]); calib_diag=calibrar; calibrar=calib_full
HL=np.load(f'{R}/horizontes_loo.npz'); Hsm=lambda h: uniform_filter(median_filter(h,11),41,mode='nearest')
uf3=lambda x: uniform_filter1d(np.where(np.isfinite(x),x,np.nanmean(x)),3)
bb,ab=butter(4,[6,45],btype='band',fs=250)
def fill(x): ok=np.isfinite(x); return np.interp(np.arange(x.size),np.where(ok)[0],x[ok])
def bp(x): return filtfilt(bb,ab,fill(x))
def neff_p(x,y):
    r=np.corrcoef(x,y)[0,1]; r1=np.corrcoef(x[:-1],x[1:])[0,1]; r2=np.corrcoef(y[:-1],y[1:])[0,1]
    Ne=max(3,len(x)*(1-r1*r2)/(1+r1*r2)); tt=r*np.sqrt((Ne-2)/max(1e-9,1-r*r)); return Ne,2*tdist.sf(abs(tt),Ne-2)
kvs_all=np.nanmedian(np.concatenate([(pozos[q]['vs']/pozos[q]['vp'])[pozos[q]['ok']]**2 for q in names])); print(f'kappa^2 (4 pozos) = {kvs_all:.3f}')
rng=np.random.default_rng(7); NN=2000
dat=lambda ii,jj: np.concatenate([np.asarray(DATA[v][ii-1:ii+2,jj-1:jj+2,ia_:ia_+n]).mean((0,1)) for v in vols3])
def logs_shift(Lb0,k): return [np.interp(np.arange(t.size)-k,np.arange(t.size),x) for x in Lb0]
def evaluar(m,m0,Lb,ok):
    P,S=slice(0,n),slice(n,2*n); lp,ls=uf3(Lb[0])[gi:gi+n],uf3(Lb[1])[gi:gi+n]; rel=lambda a,b_: np.corrcoef(a[ok],b_[ok])[0,1]
    return np.array([rel(m[P]-m0[P],lp-m0[P]),rel(m[S]-m0[S],ls-m0[S]),rel((m[P]-m[S])-(m0[P]-m0[S]),(lp-ls)-(m0[P]-m0[S])),
                     rel(bp(m[P]-m0[P]),bp(lp-m0[P])),rel(bp(m[S]-m0[S]),bp(ls-m0[S])),rel(m[P],lp),rel(m0[P],lp)])
def una(p,Gm,K,m0,Lb0,d):
    """busqueda de desplazamiento (+-16 ms) con el sintetico del pozo (ondiculas de entrenamiento) y la traza d; luego inversion y puntaje"""
    best=None
    for k in range(-SHW,SHW+1):
        Lb=logs_shift(Lb0,k); mlog=np.concatenate([np.where(np.isfinite(x[gi:gi+n]),x[gi:gi+n],m0[q*n:(q+1)*n]) for q,x in enumerate(Lb)])
        c=np.corrcoef(Gm@mlog,d)[0,1]
        if best is None or c>best[0]: best=(c,k,Lb)
    _,k,Lb=best; ok=np.isfinite(Lb[0][gi:gi+n])&np.isfinite(Lb[1][gi:gi+n]); m=m0+K@(d-Gm@m0)
    return evaluar(m,m0,Lb,ok),k,ok.sum(),m,Lb,ok


rng=np.random.default_rng(11); NN=2000
VAR=[dict(),dict(ANG=(10,25,40)),dict(ANG=(18,25,32)),dict(LCOR=4.0),dict(LCOR=24.0),dict(NF=0.25),dict(NF=4.0),dict(DIAG=True),dict(SHW=6),dict(SHW=8),dict(LFW=15),dict(LFW=60)]
def setv(v):
    g=globals(); g['ANG']=v.get('ANG',(15,25,35)); g['LCOR']=v.get('LCOR',12.0); g['NF']=v.get('NF',1.0); g['DIAG']=v.get('DIAG',False); g['SHW']=v.get('SHW',4); g['LFW']=v.get('LFW',30)
for p in [os.environ.get('WELL')]:
    tr=[q for q in names if q!=p]; globals()['H']=Hsm(HL[p.replace('-','_')])
    i,j=wells[p]; Lb0=[np.where(np.isfinite(x),x,np.nan) for x in logs(p)]
    I,J=np.meshgrid(np.arange(1,ni-1),np.arange(1,nj-1),indexing='ij'); dist=np.hypot((I-i)*dx,(J-j)*dy)
    cand=np.argwhere((dist>=600)&(dist<=3000)); sel=cand[rng.choice(len(cand),NN,replace=False)]+1
    D=np.stack([dat(a,b) for a,b in sel]); d0=dat(i,j)
    REAL=[];NUL=[]
    for v in VAR:
        setv(v); Gm,K,Cm=calibrar(tr); LF=lfm_pozos(tr); m0=m0_traza(LF,tr,i,j)
        REAL.append(una(p,Gm,K,m0,Lb0,d0)[0][0]); NUL.append([una(p,Gm,K,m0,Lb0,d)[0][0] for d in D])
    setv({}); REAL=np.array(REAL); NUL=np.array(NUL)
    rmax=REAL.max(); nmax=NUL.max(0); p_max=(1+(nmax>=rmax).sum())/(NN+1)
    pv=[(1+(NUL[k]>=REAL[k]).sum())/(NN+1) for k in range(len(VAR))]
    print(p,'relZp por variante',np.round(REAL,2),'| p',np.round(pv,4),'| max real %.2f p_max %.4f (null p90 of max %.2f)'%(rmax,p_max,np.percentile(nmax,90)))

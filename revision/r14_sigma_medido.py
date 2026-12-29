# -*- coding: utf-8 -*-
"""Revision 2: validacion de area con busqueda de desplazamiento identica para el pozo y para 2000 trazas nulas;
Sigma diagonal en el area; reduccion de varianza posterior para varios juegos de angulos; kappa^2."""
import os, sys, numpy as np
from scipy.signal import butter, filtfilt
from scipy.stats import t as tdist
R=os.path.dirname(os.path.abspath(__file__)); IA=os.path.join(os.path.dirname(R),'inversion_area'); os.chdir(IA)
src=open('a5_inversion_area.py').read().split('# ---------------- validacion LOO')[0]
src=src.replace("return Gm.astype(np.float32),K.astype(np.float32)","return Gm.astype(np.float32),K.astype(np.float32),Cm").replace("ok=pozos[q]['ok']&(t>=2.95)&(t<=3.40)","ok=pozos[q]['ok']&(t>=2.95)&(t<=3.40)&~(pozos[q].get('vs_rellenado',np.zeros(t.size,bool)) if MEAS else np.zeros(t.size,bool))")
src_diag=src.replace("C3=np.cov(np.concatenate(resid).T)","C3=np.diag(np.diag(np.cov(np.concatenate(resid).T)))")
MEAS=True
exec(src); calib_full=calibrar
exec(src_diag.replace("ok=pozos[q]['ok']&(t>=2.95)&(t<=3.40)","ok=pozos[q]['ok']&(t>=2.95)&(t<=3.40)&~pozos[q].get('vs_rellenado',np.zeros(t.size,bool))")[src_diag.index('def calibrar'):src_diag.index('def lfm_pozos')+200].split('def lfm_pozos')[0]); calib_diag=calibrar; calibrar=calib_full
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
    for k in range(-4,5):
        Lb=logs_shift(Lb0,k); mlog=np.concatenate([np.where(np.isfinite(x[gi:gi+n]),x[gi:gi+n],m0[q*n:(q+1)*n]) for q,x in enumerate(Lb)])
        c=np.corrcoef(Gm@mlog,d)[0,1]
        if best is None or c>best[0]: best=(c,k,Lb)
    _,k,Lb=best; ok=np.isfinite(Lb[0][gi:gi+n])&np.isfinite(Lb[1][gi:gi+n]); m=m0+K@(d-Gm@m0)
    return evaluar(m,m0,Lb,ok),k,ok.sum(),m,Lb,ok

WELL=os.environ.get('WELL')
def resid(y,x): A=np.c_[x,np.ones_like(x)]; return y-A@np.linalg.lstsq(A,y,rcond=None)[0]
def evaluar2(m,m0,Lb,ok,fillm):
    P,S=slice(0,n),slice(n,2*n); lp,ls=uf3(Lb[0])[gi:gi+n],uf3(Lb[1])[gi:gi+n]
    a,b_=(m[P]-m0[P])[ok],(lp-m0[P])[ok]; c,d_=(m[S]-m0[S])[ok],(ls-m0[S])[ok]
    RE=1-np.sum((lp[ok]-m[P][ok])**2)/np.sum((lp[ok]-m0[P][ok])**2)
    ok2=ok&~fillm; c2,d2,b2=(m[S]-m0[S])[ok2],(ls-m0[S])[ok2],(lp-m0[P])[ok2]; pc=np.corrcoef(resid(c2,b2),resid(d2,b2))[0,1]; zs_meas=np.corrcoef((m[S]-m0[S])[ok2],(ls-m0[S])[ok2])[0,1] if ok2.sum()>10 else np.nan
    return np.array([RE,pc,zs_meas])
def una2(p,Gm,K,m0,Lb0,d,fill0):
    best=None
    for k in range(-4,5):
        Lb=logs_shift(Lb0,k); mlog=np.concatenate([np.where(np.isfinite(x[gi:gi+n]),x[gi:gi+n],m0[q*n:(q+1)*n]) for q,x in enumerate(Lb)])
        c=np.corrcoef(Gm@mlog,d)[0,1]
        if best is None or c>best[0]: best=(c,k,Lb)
    _,k,Lb=best; ok=np.isfinite(Lb[0][gi:gi+n])&np.isfinite(Lb[1][gi:gi+n]); m=m0+K@(d-Gm@m0)
    fm=np.interp(np.arange(fill0.size)-k,np.arange(fill0.size),fill0.astype(float))[gi:gi+n]>0.5
    return np.concatenate([evaluar(m,m0,Lb,ok),evaluar2(m,m0,Lb,ok,fm)]),k,ok,fm,Lb
out={}
for p in ([WELL] if WELL else names):
    tr=[q for q in names if q!=p]; Gm,K,Cm=calibrar(tr); LF=lfm_pozos(tr); globals()['H']=Hsm(HL[p.replace('-','_')])
    i,j=wells[p]; m0=m0_traza(LF,tr,i,j); Lb0=[np.where(np.isfinite(x),x,np.nan) for x in logs(p)]
    fill0=pozos[p].get('vs_rellenado',np.zeros(t.size,bool))
    real,k,ok,fm,Lb=una2(p,Gm,K,m0,Lb0,dat(i,j),fill0)
    # linea base sin datos (d=0) con el mismo desplazamiento
    m00=m0+K@(np.zeros(Gm.shape[0])-Gm@m0); base=evaluar(m00,m0,Lb,ok)
    I,J=np.meshgrid(np.arange(1,ni-1),np.arange(1,nj-1),indexing='ij'); dist=np.hypot((I-i)*dx,(J-j)*dy)
    cand=np.argwhere((dist>=600)&(dist<=3000)); sel=cand[rng.choice(len(cand),min(NN,len(cand)),replace=False)]+1
    dd=np.hypot((sel[:,0]-i)*dx,(sel[:,1]-j)*dy)
    nul=np.array([una2(p,Gm,K,m0,Lb0,dat(a,b),fill0)[0] for a,b in sel])
    out[p]=dict(real=real,nul=nul,dist=dd,base=base,nfill=int((fm&ok).sum()),N=int(ok.sum()))
    pe=(1+(nul>=real).sum(0))/(len(nul)+1)
    print(p,'N',ok.sum(),'filledVs',int((fm&ok).sum()),'| base(d=0) relZp %.2f relZs %.2f'%(base[0],base[1]))
    print('  real',np.round(real,3)); print('  p   ',np.round(pe,4))
    Gd,Kd,_=calib_diag(tr); md=m0+Kd@(dat(i,j)-Gd@m0); print('  diag relZp %.2f relZs %.2f'%tuple(evaluar(md,m0,Lb,ok)[:2]))
    for lo,hi in [(600,1000),(1000,2000),(2000,3000)]:
        s_=(dd>=lo)&(dd<hi); print('  ring',lo,hi,'n',s_.sum(),'p relZp %.4f'%((1+(nul[s_,0]>=real[0]).sum())/(s_.sum()+1)),'p90 %.2f'%np.percentile(nul[s_,0],90))
    np.save(f'{R}/r14_{p}.npy',out[p],allow_pickle=True)

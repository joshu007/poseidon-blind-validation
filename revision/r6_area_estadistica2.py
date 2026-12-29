# -*- coding: utf-8 -*-
"""Revision 2: validacion de area con busqueda de desplazamiento identica para el pozo y para 2000 trazas nulas;
Sigma diagonal en el area; reduccion de varianza posterior para varios juegos de angulos; kappa^2."""
import os, sys, numpy as np
from scipy.signal import butter, filtfilt
from scipy.stats import t as tdist
R=os.path.dirname(os.path.abspath(__file__)); IA=os.path.join(os.path.dirname(R),'inversion_area'); os.chdir(IA)
src=open('a5_inversion_area.py').read().split('# ---------------- validacion LOO')[0]
src=src.replace("return Gm.astype(np.float32),K.astype(np.float32)","return Gm.astype(np.float32),K.astype(np.float32),Cm")
src_diag=src.replace("C3=np.cov(np.concatenate(resid).T)","C3=np.diag(np.diag(np.cov(np.concatenate(resid).T)))")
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
    for k in range(-4,5):
        Lb=logs_shift(Lb0,k); mlog=np.concatenate([np.where(np.isfinite(x[gi:gi+n]),x[gi:gi+n],m0[q*n:(q+1)*n]) for q,x in enumerate(Lb)])
        c=np.corrcoef(Gm@mlog,d)[0,1]
        if best is None or c>best[0]: best=(c,k,Lb)
    _,k,Lb=best; ok=np.isfinite(Lb[0][gi:gi+n])&np.isfinite(Lb[1][gi:gi+n]); m=m0+K@(d-Gm@m0)
    return evaluar(m,m0,Lb,ok),k,ok.sum(),m,Lb,ok
res={}; NUL={}
for p in names:
    tr=[q for q in names if q!=p]; Gm,K,Cm=calibrar(tr); LF=lfm_pozos(tr); globals()['H']=Hsm(HL[p.replace('-','_')])
    i,j=wells[p]; m0=m0_traza(LF,tr,i,j); Lb0=[np.where(np.isfinite(x),x,np.nan) for x in logs(p)]
    real,k,N,m,Lb,ok=una(p,Gm,K,m0,Lb0,dat(i,j))
    I,J=np.meshgrid(np.arange(1,ni-1),np.arange(1,nj-1),indexing='ij'); dist=np.hypot((I-i)*dx,(J-j)*dy)
    cand=np.argwhere((dist>=600)&(dist<=3000)); sel=cand[rng.choice(len(cand),min(NN,len(cand)),replace=False)]+1
    nul=np.array([una(p,Gm,K,m0,Lb0,dat(a,b))[0] for a,b in sel]); NUL[p]=nul
    pe=(1+(nul>=real).sum(0))/(len(nul)+1); z=(real-nul.mean(0))/nul.std(0)
    lp=uf3(Lb[0])[gi:gi+n]; Ne,pN=neff_p((m[:n]-m0[:n])[ok],(lp-m0[:n])[ok])
    # Sigma diagonal en el area
    Gd,Kd,_=calib_diag(tr); md=m0+Kd@(dat(i,j)-Gd@m0); rd=evaluar(md,m0,Lb,ok)
    res[p]=dict(real=real,pe=pe,z=z,p90=np.percentile(nul,90,0),mean=nul.mean(0),sd=nul.std(0),k=4*k,N=N,Ne=Ne,pN=pN,diag=rd)
    print(f'{p:11s} shift {4*k:+d} ms N={N} Neff={Ne:.0f} | relZp {real[0]:+.2f} p={pe[0]:.4f} z={z[0]:.1f} | relZs {real[1]:+.2f} p={pe[1]:.4f} z={z[1]:.1f} | relVpVs {real[2]:+.2f} p={pe[2]:.4f} | bandZp {real[3]:+.2f} p={pe[3]:.4f} | bandZs {real[4]:+.2f} p={pe[4]:.4f} | abs {real[5]:.2f} LFM {real[6]:.2f} | tNeff p {pN:.3f} | diagSigma relZp {rd[0]:+.2f} relZs {rd[1]:+.2f} relVpVs {rd[2]:+.2f}')
np.save(f'{R}/r6_area.npy',res,allow_pickle=True); np.savez(f'{R}/r6_nulos.npz',**{k.replace('-','_'):v for k,v in NUL.items()})
# reduccion de varianza posterior para varios juegos de angulos (calibracion con los 4 pozos)
print('reduccion de varianza (4 pozos): angulos -> lnZp lnZs lnrho lnVpVs')
out=[]
for ang in [(15,25,35),(10,20,30),(20,30,40),(10,25,40),(5,20,45),(18,25,32)]:
    globals()['ANG']=ang; Gm,K,Cm=calibrar(names); Cp=Cm-K@Gm@Cm; dg=np.diag(Cp); dm=np.diag(Cm); c=slice(10,n-10)
    cps=np.array([Cp[q,n+q] for q in range(n)]); cps0=np.array([Cm[q,n+q] for q in range(n)])
    red=lambda v,p_: 1-np.mean(v[c])/np.mean(p_[c])
    r_=(red(dg[:n],dm[:n]),red(dg[n:2*n],dm[n:2*n]),red(dg[2*n:],dm[2*n:]),red(dg[:n]+dg[n:2*n]-2*cps,dm[:n]+dm[n:2*n]-2*cps0)); out.append((ang,)+r_)
    print(' ',ang,' '.join(f'{v:.2f}' for v in r_))
globals()['ANG']=(15,25,35)
np.save(f'{R}/r6_angulos_varred.npy',np.array(out,dtype=object))

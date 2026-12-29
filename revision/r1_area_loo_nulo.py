# -*- coding: utf-8 -*-
"""Revision: validacion ciega del area con horizonte LOO, nulo amplio (300 trazas a 0.6-3 km), p-valores empiricos y por N efectivo,
puntaje relativo en banda sismica (6-45 Hz), covarianza posterior (resolucion y cobertura), experimento de desplazamiento del LFM."""
import os, sys, numpy as np
from scipy.signal import butter, filtfilt
from scipy.stats import t as tdist
R=os.path.dirname(os.path.abspath(__file__)); IA=os.path.join(os.path.dirname(R),'inversion_area'); os.chdir(IA)
src=open('a5_inversion_area.py').read().split('# ---------------- validacion LOO')[0]
src=src.replace("return Gm.astype(np.float32),K.astype(np.float32)","return Gm.astype(np.float32),K.astype(np.float32),Cm")
exec(src)
HL=np.load(f'{R}/horizontes_loo.npz'); Hsm=lambda h: uniform_filter(median_filter(h,11),41,mode='nearest')
H_orig=H.copy(); errLOO={'Poseidon-1':47.6,'Poseidon-2':4.6,'Boreas-1':95.3,'Kronos-1':12.8}
bb,ab=butter(4,[6,45],btype='band',fs=250)
def fill(x): ok=np.isfinite(x); return np.interp(np.arange(x.size),np.where(ok)[0],x[ok])
def bp(x): return filtfilt(bb,ab,fill(x))
def neff_p(x,y):
    r=np.corrcoef(x,y)[0,1]; r1=np.corrcoef(x[:-1],x[1:])[0,1]; r2=np.corrcoef(y[:-1],y[1:])[0,1]
    N=len(x); Ne=max(3,N*(1-r1*r2)/(1+r1*r2)); tt=r*np.sqrt((Ne-2)/max(1e-9,1-r*r)); return Ne, 2*tdist.sf(abs(tt),Ne-2)
uf3=lambda x: uniform_filter1d(np.where(np.isfinite(x),x,np.nanmean(x)),3)
rng=np.random.default_rng(1)
def puntajes(m,m0,Lb,ok):
    P,S=slice(0,n),slice(n,2*n); lp,ls=uf3(Lb[0])[gi:gi+n],uf3(Lb[1])[gi:gi+n]
    rel=lambda a,b_: cc(a[ok],b_[ok])
    rP=rel(m[P]-m0[P],lp-m0[P]); rS=rel(m[S]-m0[S],ls-m0[S]); rV=rel((m[P]-m[S])-(m0[P]-m0[S]),(lp-ls)-(m0[P]-m0[S]))
    bP=rel(bp(m[P]-m0[P]),bp(lp-m0[P])); bS=rel(bp(m[S]-m0[S]),bp(ls-m0[S]))
    aZ=rel(m[P],lp); aZ0=rel(m0[P],lp)
    return np.array([rP,rS,rV,bP,bS,aZ,aZ0])
labs=['relZp','relZs','relVpVs','bandZp','bandZs','absZp','absZp_LFM']
res={}
for modo in ['orig','loo']:
    print(f'\n===== horizonte: {modo} =====')
    for p in names:
        tr=[q for q in names if q!=p]; Gm,K,Cm=calibrar(tr); LF=lfm_pozos(tr)
        H=H_orig if modo=='orig' else Hsm(HL[p.replace('-','_')])
        globals()['H']=H
        i,j=wells[p]; m0=m0_traza(LF,tr,i,j)
        dat=lambda ii,jj: np.concatenate([np.asarray(DATA[v][ii-1:ii+2,jj-1:jj+2,ia_:ia_+n]).mean((0,1)) for v in vols3])
        Lb=logs(p); kb=shift_amarre[p]/4.0
        Lb=[np.interp(np.arange(t.size)-kb,np.arange(t.size),np.where(np.isfinite(x),x,np.nan)) for x in Lb]
        ok=np.isfinite(Lb[0][gi:gi+n])&np.isfinite(Lb[1][gi:gi+n])
        m=m0+K@(dat(i,j)-Gm@m0); real=puntajes(m,m0,Lb,ok)
        # nulo: 300 trazas a 0.6-3 km del pozo, misma LFM y perfiles del pozo ciego
        I,J=np.meshgrid(np.arange(1,ni-1),np.arange(1,nj-1),indexing='ij'); dist=np.hypot((I-i)*dx,(J-j)*dy)
        cand=np.argwhere((dist>=600)&(dist<=3000)); sel=cand[rng.choice(len(cand),min(300,len(cand)),replace=False)]+1
        nul=np.array([puntajes(m0+K@(dat(a,b)-Gm@m0),m0,Lb,ok) for a,b in sel])
        pe=(1+(nul>=real).sum(0))/(len(nul)+1)
        lp=uf3(Lb[0])[gi:gi+n]; Ne,pN=neff_p((m[:n]-m0[:n])[ok],(lp-m0[:n])[ok])
        res[(modo,p)]=dict(real=real,p90=np.percentile(nul,90,0),pe=pe,Ne=Ne,pN=pN,n=ok.sum())
        print(f'{p:11s} n={ok.sum()} Neff={Ne:.0f} | '+' | '.join(f'{l} {real[k]:+.2f} (p90 {np.percentile(nul[:,k],90):.2f}, p={pe[k]:.3f})' for k,l in enumerate(labs[:5]))+f' | absZp {real[5]:.2f} LFM {real[6]:.2f} | p_Neff relZp {pN:.3f}')
        if modo=='loo':
            # covarianza posterior y cobertura
            Cp=Cm-K@Gm@Cm; dg=np.diag(Cp); dm=np.diag(Cm); c=slice(10,n-10)
            vP,vS,vD=dg[:n],dg[n:2*n],dg[2*n:]; pP,pS,pD=dm[:n],dm[n:2*n],dm[2*n:]
            cPS=np.array([Cp[k,n+k] for k in range(n)]); cPS0=np.array([Cm[k,n+k] for k in range(n)])
            vV=vP+vS-2*cPS; pV=pP+pS-2*cPS0
            red=lambda v,p_: 1-np.mean(v[c])/np.mean(p_[c])
            sP=np.sqrt(vP); sS=np.sqrt(vS); ls_=uf3(Lb[1])[gi:gi+n]
            covP=np.mean(abs(lp-m[:n])[ok]<=2*sP[ok]); covS=np.mean(abs(ls_-m[n:2*n])[ok]<=2*sS[ok])
            res[(modo,p)].update(red=np.array([red(vP,pP),red(vS,pS),red(vD,pD),red(vV,pV)]),cov=np.array([covP,covS]),sd=np.array([np.mean(np.sqrt(vP[c])),np.mean(np.sqrt(pP[c]))]))
            print(f'   reduccion de varianza: lnZp {red(vP,pP):.2f} lnZs {red(vS,pS):.2f} lnrho {red(vD,pD):.2f} lnVpVs {red(vV,pV):.2f} | cobertura 2sigma Zp {covP:.2f} Zs {covS:.2f}')
            # LFM desplazado (P2, Kronos) y horizonte oraculo (P1, Boreas)
            # NOTA: np.roll envuelve la ventana; el resultado publicado usa r1c_lfm_shift_corregido.py
            if p in ('Poseidon-2','Kronos-1'):
                fila=[]
                for s in [-24,-12,-6,-3,0,3,6,12,24]:
                    m0s=np.concatenate([np.roll(m0[k*n:(k+1)*n],s) for k in range(3)]); ms=m0s+K@(dat(i,j)-Gm@m0s); fila.append((s*4,)+tuple(puntajes(ms,m0s,Lb,ok)[[0,5,6]]))
                res[(modo,p)]['shift']=np.array(fila); print('   LFM desplazado (ms, relZp, absZp, absLFM):',[tuple(round(v,2) for v in f) for f in fila])
            else:
                Ho=H.copy(); Ho[i-2:i+3,j-2:j+3]-=errLOO[p]/1000; globals()['H']=Ho; m0o=m0_traza(LF,tr,i,j); mo=m0o+K@(dat(i,j)-Gm@m0o)
                po=puntajes(mo,m0o,Lb,ok); res[(modo,p)]['oracle']=po; globals()['H']=H
                print(f'   horizonte oraculo: relZp {po[0]:+.2f} relZs {po[1]:+.2f} absZp {po[5]:.2f} (LFM {po[6]:.2f})')
np.save(f'{R}/r1_resultados.npy',res,allow_pickle=True)

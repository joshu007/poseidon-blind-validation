# -*- coding: utf-8 -*-
"""Paso 4: ML con el mismo protocolo ciego (dejar un pozo fuera) y nulos (300 trazas a 0.6-3 km).
4a) Regresion de la parte RELATIVA (log - LFM) de lnZp, lnZs, ln(Vp/Vs) desde near/mid/far (ventana +-28 ms): Ridge y Random Forest.
4b) Fuga del LFM: modelo de ln(Vp/Vs) ABSOLUTO con atributos sismica+LFM vs solo LFM (tipo Farfour et al.)."""
import os, sys, numpy as np, time
EXT=os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(os.path.dirname(EXT),'revision'))
src=open('r1_area_loo_nulo.py').read()
pre=src.split("res={}")[0].replace("R=os.path.dirname(os.path.abspath(__file__))","R=os.getcwd()"); exec(pre)
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
HW=int(os.environ.get('HW','7')); idxw=np.arange(-HW,HW+1)
def traza(ii,jj): return np.stack([np.asarray(DATA[v][ii-1:ii+2,jj-1:jj+2,ia_:ia_+n]).mean((0,1)) for v in vols3],0)   # (3,n)
def feats(D3,ks):
    Dp=np.pad(D3,((0,0),(HW,HW)),mode='edge'); return np.stack([Dp[:,k+HW+idxw].ravel() for k in ks],0)
def objetivo(p,m0):
    Lb=logs(p); kb=shift_amarre[p]/4.0
    Lb=[np.interp(np.arange(t.size)-kb,np.arange(t.size),np.where(np.isfinite(x),x,np.nan)) for x in Lb]
    lp,ls=uf3(Lb[0])[gi:gi+n],uf3(Lb[1])[gi:gi+n]; ok=np.isfinite(Lb[0][gi:gi+n])&np.isfinite(Lb[1][gi:gi+n])
    Y=np.stack([lp-m0[:n],ls-m0[n:2*n],(lp-ls)-(m0[:n]-m0[n:2*n])],1); A=np.stack([lp,ls,lp-ls],1)
    return Y,A,ok
modelos={'Ridge':lambda: RidgeCV(alphas=np.logspace(-2,4,25)),'RF':lambda: RandomForestRegressor(300,min_samples_leaf=5,max_features=0.3,random_state=0,n_jobs=2)}
cc_=lambda a,b: np.corrcoef(a,b)[0,1]
res={}; t0=time.time()
SEL=[x for x in names if x in os.environ.get('POZOS','').split(',')] or names
for p in SEL:
    tr=[q for q in names if q!=p]; LF=lfm_pozos(tr); globals()['H']=Hsm(HL[p.replace('-','_')])
    Xtr=[];Ytr=[];Atr=[];M0tr=[]
    for q in tr:
        i,j=wells[q]; m0q=m0_traza(LF,tr,i,j); Y,A,ok=objetivo(q,m0q); ks=np.where(ok)[0]
        D3=traza(i,j); Xtr.append(feats(D3,ks)); Ytr.append(Y[ks]); Atr.append(A[ks]); M0tr.append(np.stack([m0q[:n],m0q[n:2*n],m0q[:n]-m0q[n:2*n]],1)[ks])
    Xtr=np.concatenate(Xtr); Ytr=np.concatenate(Ytr); Atr=np.concatenate(Atr); M0tr=np.concatenate(M0tr)
    sc=Xtr.std(0)+1e-9; Xtr=Xtr/sc
    i,j=wells[p]; m0=m0_traza(LF,tr,i,j); Y,A,ok=objetivo(p,m0); ks=np.where(ok)[0]; M0b=np.stack([m0[:n],m0[n:2*n],m0[:n]-m0[n:2*n]],1)[ks]
    I,J=np.meshgrid(np.arange(1,ni-1),np.arange(1,nj-1),indexing='ij'); dist=np.hypot((I-i)*dx,(J-j)*dy)
    rng=np.random.default_rng(1); cand=np.argwhere((dist>=600)&(dist<=3000)); sel=cand[rng.choice(len(cand),min(300,len(cand)),replace=False)]+1
    Xb=feats(traza(i,j),ks)/sc; Xn=[feats(traza(a,b),ks)/sc for a,b in sel]
    for nom,mk in modelos.items():
        real=[];pe=[];p90=[]
        for k in range(3):
            mdl=mk().fit(Xtr,Ytr[:,k]); r=cc_(mdl.predict(Xb),Y[ks,k]); nul=np.array([cc_(mdl.predict(x),Y[ks,k]) for x in Xn])
            real.append(r); pe.append((1+(nul>=r).sum())/(len(nul)+1)); p90.append(np.percentile(nul,90))
        res[('4a',nom,p)]=dict(real=np.array(real),pe=np.array(pe),p90=np.array(p90),n=len(ks))
        print(f'4a {nom:5s} {p:11s} n={len(ks)} | rel lnZp {real[0]:+.2f} (p={pe[0]:.3f}) lnZs {real[1]:+.2f} (p={pe[1]:.3f}) lnVpVs {real[2]:+.2f} (p={pe[2]:.3f}) [{time.time()-t0:.0f}s]',flush=True)
    # 4b: Vp/Vs absoluto con RF; atributos: sismica + LFM (3 curvas) vs solo LFM
    for nom,Xa,Xab,Xan in [('sis+LFM',np.hstack([Xtr,M0tr]),np.hstack([Xb,M0b]),[np.hstack([x,M0b]) for x in Xn]),('soloLFM',M0tr,M0b,None)]:
        mdl=modelos['RF']().fit(Xa,Atr[:,2]); r=cc_(mdl.predict(Xab),A[ks,2])
        if Xan is not None:
            nul=np.array([cc_(mdl.predict(x),A[ks,2]) for x in Xan]); pe_=(1+(nul>=r).sum())/(len(nul)+1); extra=f' (nulo p90 {np.percentile(nul,90):.2f}, p={pe_:.3f})'
        else: extra=''; pe_=np.nan; nul=None
        res[('4b',nom,p)]=dict(r=r,pe=pe_)
        print(f'4b {nom:8s} {p:11s} r absoluto lnVpVs {r:+.2f}{extra}',flush=True)
np.save(f'{EXT}/f5_resultados_'+'_'.join(SEL)+'.npy',res,allow_pickle=True); print('listo',time.time()-t0)

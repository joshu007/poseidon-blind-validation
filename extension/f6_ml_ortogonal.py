# -*- coding: utf-8 -*-
"""Paso 4c: control de acoplamiento para el ML (analogo al a priori diagonal): se predice la parte de lnZs y ln(Vp/Vs) relativos
que NO esta explicada por lnZp relativo (beta ajustado solo en pozos de entrenamiento). Si el puntaje cae a nivel nulo,
el ML 'acierta' Zs y Vp/Vs solo via su correlacion con Zp."""
import os, sys, numpy as np, time
EXT=os.path.dirname(os.path.abspath(__file__))
s=open(f'{EXT}/f5_ml_ciego.py').read().split("res={}; t0=time.time()")[0].replace("EXT=os.path.dirname(os.path.abspath(__file__))",f"EXT='{EXT}'"); exec(s)
res={}; t0=time.time()
SEL=[x for x in names if x in os.environ.get('POZOS','').split(',')] or names
for p in SEL:
    tr=[q for q in names if q!=p]; LF=lfm_pozos(tr); globals()['H']=Hsm(HL[p.replace('-','_')])
    Xtr=[];Ytr=[]
    for q in tr:
        i,j=wells[q]; m0q=m0_traza(LF,tr,i,j); Y,A,ok=objetivo(q,m0q); ks=np.where(ok)[0]; Xtr.append(feats(traza(i,j),ks)); Ytr.append(Y[ks])
    Xtr=np.concatenate(Xtr); Ytr=np.concatenate(Ytr); sc=Xtr.std(0)+1e-9; Xtr=Xtr/sc
    b_s=(Ytr[:,0]@Ytr[:,1])/(Ytr[:,0]@Ytr[:,0]); b_v=(Ytr[:,0]@Ytr[:,2])/(Ytr[:,0]@Ytr[:,0])
    To=np.stack([Ytr[:,1]-b_s*Ytr[:,0],Ytr[:,2]-b_v*Ytr[:,0]],1)
    i,j=wells[p]; m0=m0_traza(LF,tr,i,j); Y,A,ok=objetivo(p,m0); ks=np.where(ok)[0]; Yo=np.stack([Y[ks,1]-b_s*Y[ks,0],Y[ks,2]-b_v*Y[ks,0]],1)
    I,J=np.meshgrid(np.arange(1,ni-1),np.arange(1,nj-1),indexing='ij'); dist=np.hypot((I-i)*dx,(J-j)*dy)
    rng=np.random.default_rng(1); cand=np.argwhere((dist>=600)&(dist<=3000)); sel=cand[rng.choice(len(cand),min(300,len(cand)),replace=False)]+1
    Xb=feats(traza(i,j),ks)/sc; Xn=[feats(traza(a,b),ks)/sc for a,b in sel]
    for nom in os.environ.get('MODELOS','Ridge,RF').split(','):
        real=[];pe=[]
        for k in range(2):
            mdl=modelos[nom]().fit(Xtr,To[:,k]); r=cc_(mdl.predict(Xb),Yo[:,k]); nul=np.array([cc_(mdl.predict(x),Yo[:,k]) for x in Xn])
            real.append(r); pe.append((1+(nul>=r).sum())/(len(nul)+1))
        res[(nom,p)]=dict(real=np.array(real),pe=np.array(pe),beta=(b_s,b_v))
        print(f'4c {nom:5s} {p:11s} beta Zs {b_s:.2f} VpVs {b_v:.2f} | lnZs|Zp {real[0]:+.2f} (p={pe[0]:.3f}) lnVpVs|Zp {real[1]:+.2f} (p={pe[1]:.3f}) [{time.time()-t0:.0f}s]',flush=True)
np.save(f'{EXT}/f6_resultados_'+'_'.join(SEL)+'.npy',res,allow_pickle=True); print('listo')

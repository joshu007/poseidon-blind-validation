# -*- coding: utf-8 -*-
"""Paso 2c: validacion ciega del area con LFM guiado por la superficie de aplanamiento global (f2), construida SIN el pozo ciego.
Mismo protocolo que revision/r1 (300 nulos a 0.6-3 km, p empirico, puntajes relativos y absolutos). Configuracion fija: ST=4, MAXL=60 ms, POW=2."""
import os, sys, numpy as np, time
EXT=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,EXT)
import f2_horizonte_fallas as F
F.G[4]=F.nodos(4); gi_,gj_,tr_=F.G[4]; F.E[(4,15)]=(F.lag_pares(tr_[:-1],tr_[1:],15),F.lag_pares(tr_[:,:-1],tr_[:,1:],15))
def H_ls(anclas):
    f=F.superficie(4,15,2,anclas); I,J=np.meshgrid(np.arange(F.ni),np.arange(F.nj),indexing='ij')
    return f(np.stack([I.ravel(),J.ravel()],1)).reshape(F.ni,F.nj).astype(np.float32)
os.chdir(os.path.join(os.path.dirname(EXT),'revision'))
src=open('r1_area_loo_nulo.py').read()
pre=src.split("res={}")[0].replace("R=os.path.dirname(os.path.abspath(__file__))","R=os.getcwd()"); exec(pre)
res={}; rng=np.random.default_rng(1)
for p in names:
    tr=[q for q in names if q!=p]; Gm,K,Cm=calibrar(tr); LF=lfm_pozos(tr)
    globals()['H']=H_ls(tr)
    i,j=wells[p]; m0=m0_traza(LF,tr,i,j)
    dat=lambda ii,jj: np.concatenate([np.asarray(DATA[v][ii-1:ii+2,jj-1:jj+2,ia_:ia_+n]).mean((0,1)) for v in vols3])
    Lb=logs(p); kb=shift_amarre[p]/4.0
    Lb=[np.interp(np.arange(t.size)-kb,np.arange(t.size),np.where(np.isfinite(x),x,np.nan)) for x in Lb]
    ok=np.isfinite(Lb[0][gi:gi+n])&np.isfinite(Lb[1][gi:gi+n])
    m=m0+K@(dat(i,j)-Gm@m0); real=puntajes(m,m0,Lb,ok)
    I,J=np.meshgrid(np.arange(1,ni-1),np.arange(1,nj-1),indexing='ij'); dist=np.hypot((I-i)*dx,(J-j)*dy)
    cand=np.argwhere((dist>=600)&(dist<=3000)); sel=cand[rng.choice(len(cand),min(300,len(cand)),replace=False)]+1
    nul=np.array([puntajes(m0+K@(dat(a,b)-Gm@m0),m0,Lb,ok) for a,b in sel])
    pe=(1+(nul>=real).sum(0))/(len(nul)+1)
    res[p]=dict(real=real,p90=np.percentile(nul,90,0),pe=pe,n=ok.sum(),errH=1000*(H[i,j]-mont[p]) if 'mont' in globals() else np.nan)
    print(f'{p:11s} n={ok.sum()} | '+' | '.join(f'{l} {real[k]:+.2f} (p90 {np.percentile(nul[:,k],90):.2f}, p={pe[k]:.3f})' for k,l in enumerate(labs[:5]))+f' | absZp {real[5]:.2f} LFM {real[6]:.2f}',flush=True)
np.save(f'{EXT}/f3_resultados.npy',res,allow_pickle=True)
# produccion: superficie con los 4 pozos
np.save(f'{EXT}/superficie_ls_4pozos.npy',H_ls(names)); print('listo')

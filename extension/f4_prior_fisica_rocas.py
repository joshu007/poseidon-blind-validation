# -*- coding: utf-8 -*-
"""Paso 3: a priori restringido por fisica de rocas en la inversion bayesiana del area, validacion ciega con nulos (protocolo r1).
Variantes de la covarianza 3x3 (ln Zp, ln Zs, ln rho) de los residuos log-LFM:
  EMP   : empirica de los pozos de entrenamiento (la del articulo)
  DIAG  : diagonal (sin acoplamiento; control)
  RP    : acoplamiento por fisica de rocas publicada (Castagna mudrock Vs=0.8621Vp-1.1724 km/s; Gardner rho~Vp^0.25),
          solo var(dlnVp) y varianzas residuales se toman de los pozos
  RPF   : RP + termino de fluido de Gassmann (gas vs salmuera, Poseidon-1), pi=0.5: C += pi(1-pi) d d^T
Se reporta ademas la reduccion de varianza a posteriori en la direccion del fluido d (resolubilidad del fluido)."""
import os, sys, numpy as np
EXT=os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(os.path.dirname(EXT),'revision'))
src=open('r1_area_loo_nulo.py').read()
pre=src.split("res={}")[0].replace("R=os.path.dirname(os.path.abspath(__file__))","R=os.getcwd()"); exec(pre)
from scipy.linalg import toeplitz
FR=np.load('../avo/fisica_rocas_P1.npz')
d_fl=np.array([np.median(np.log(FR['rho']*FR['vp'])-np.log(FR['rhob']*FR['vpb'])),
               np.median(np.log(FR['rho']*FR['vs'])-np.log(FR['rhob']*FR['vsb'])),
               np.median(np.log(FR['rho'])-np.log(FR['rhob']))])
print('vector de fluido gas-salmuera (dlnZp, dlnZs, dlnrho):',np.round(d_fl,4),'| dln(Vp/Vs)=%.4f'%(d_fl[0]-d_fl[1]))
def residuos(ws_):
    out=[]
    for q in ws_:
        L_=logs(q); mq=lfm([q],None); ok=pozos[q]['ok']&(t>=2.95)&(t<=3.40)
        out.append(np.stack([L_[k][ok]-mq[k][ok] for k in range(3)],1))
    return np.concatenate(out)
def C3_modo(ws_,modo):
    E=residuos(ws_); Ce=np.cov(E.T)
    if modo=='EMP': return Ce
    if modo=='DIAG': return np.diag(np.diag(Ce))
    # RP: dlnVp de los logs; acoplamientos teoricos
    vp=np.concatenate([pozos[q]['vp'][pozos[q]['ok']&(t>=2.95)&(t<=3.40)] for q in ws_])/1000.
    vs_c=0.8621*vp-1.1724; cs=np.median(0.8621*vp/vs_c); cr=0.25           # dlnVs=cs dlnVp ; dlnrho=cr dlnVp
    lnvp=E[:,0]-E[:,2]                                                    # dlnVp = dlnZp - dlnrho
    v=np.var(lnvp); J=np.array([1+cr,cs+cr,cr])                           # (dlnZp,dlnZs,dlnrho) por unidad de dlnVp
    C=v*np.outer(J,J)
    # residuo independiente de Vs y rho respecto de la relacion (desde los logs)
    rs=(E[:,1]-E[:,2])-cs*lnvp; rr=E[:,2]-cr*lnvp
    C+=np.var(rs)*np.outer([0,1,0],[0,1,0])+np.var(rr)*np.outer([1,1,1],[1,1,1])
    if modo=='RPF': C=C+0.25*np.outer(d_fl,d_fl)
    return C
def calibrar_m(ws_,modo):
    ws=[];sig=[]
    for v,th in zip(vols,ANG):
        Rr={p:aki(pozos[p]['vp'],pozos[p]['vs'],pozos[p]['rho'],th) for p in names}
        w,s2=wav(Rr,ws_,v); ws.append(w); sig.append(s2)
    kvs=np.nanmedian(np.concatenate([(pozos[q]['vs']/pozos[q]['vp'])[pozos[q]['ok']]**2 for q in ws_]))
    Gm=operador(ws,ANG,kvs,n); C3=C3_modo(ws_,modo)
    Cm=np.kron(C3,toeplitz(np.exp(-np.arange(n)*4.0/12))); Ce=np.diag(np.concatenate([np.full(n,s) for s in sig]))
    K=Cm@Gm.T@np.linalg.inv(Gm@Cm@Gm.T+Ce); return Gm,K,Cm,C3
res={}; c=slice(10,n-10)
for modo in ['EMP','DIAG','RP','RPF']:
    rng=np.random.default_rng(1); print(f'\n===== a priori {modo} =====',flush=True)
    for p in names:
        tr=[q for q in names if q!=p]; Gm,K,Cm,C3=calibrar_m(tr,modo); LF=lfm_pozos(tr); globals()['H']=Hsm(HL[p.replace('-','_')])
        i,j=wells[p]; m0=m0_traza(LF,tr,i,j)
        dat=lambda ii,jj: np.concatenate([np.asarray(DATA[v][ii-1:ii+2,jj-1:jj+2,ia_:ia_+n]).mean((0,1)) for v in vols3])
        Lb=logs(p); kb=shift_amarre[p]/4.0
        Lb=[np.interp(np.arange(t.size)-kb,np.arange(t.size),np.where(np.isfinite(x),x,np.nan)) for x in Lb]
        ok=np.isfinite(Lb[0][gi:gi+n])&np.isfinite(Lb[1][gi:gi+n])
        m=m0+K@(dat(i,j)-Gm@m0); real=puntajes(m,m0,Lb,ok)
        I,J=np.meshgrid(np.arange(1,ni-1),np.arange(1,nj-1),indexing='ij'); dist=np.hypot((I-i)*dx,(J-j)*dy)
        cand=np.argwhere((dist>=600)&(dist<=3000)); sel=cand[rng.choice(len(cand),min(300,len(cand)),replace=False)]+1
        nul=np.array([puntajes(m0+K@(dat(a,b)-Gm@m0),m0,Lb,ok) for a,b in sel]); pe=(1+(nul>=real).sum(0))/(len(nul)+1)
        Cp=Cm-K@Gm@Cm
        def red(u):   # reduccion de varianza en la direccion u (por muestra) en el centro de la ventana
            U=np.kron(u[None,:],np.eye(n)); vpst=np.diag(U@Cp@U.T); vpri=np.diag(U@Cm@U.T); return 1-np.mean(vpst[c])/np.mean(vpri[c])
        rv=np.array([red(np.array([1.,0,0])),red(np.array([0,1.,0])),red(np.array([1.,-1,0])),red(d_fl/np.linalg.norm(d_fl))])
        res[(modo,p)]=dict(real=real,p90=np.percentile(nul,90,0),pe=pe,n=ok.sum(),red=rv,C3=C3)
        print(f'{p:11s} | '+' | '.join(f'{l} {real[k]:+.2f} (p={pe[k]:.3f})' for k,l in enumerate(labs[:3]))+
              f' | absZp {real[5]:.2f} (LFM {real[6]:.2f}) | red.var Zp {rv[0]:.2f} Zs {rv[1]:.2f} VpVs {rv[2]:.2f} fluido {rv[3]:.2f}',flush=True)
np.save(f'{EXT}/f4_resultados.npy',res,allow_pickle=True); print('listo')

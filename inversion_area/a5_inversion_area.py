# -*- coding: utf-8 -*-
"""Inversion simultanea bayesiana del area (831 x 531 trazas). Calibracion (ondiculas, ruido, a priori) con los 4 pozos.
LFM: IDW de los 4 pozos, cada uno desplazado segun el horizonte seguido (Montara+40 ms, suavizado). Validacion LOO en pozos."""
import numpy as np, os, sys, time
os.chdir('../inversion'); sys.argv=['x','15,25,35']
exec(open('paso2_inversion.py').read().split('# ---------- validacion ciega ----------')[0])
os.chdir('../inversion_area')
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.linalg import toeplitz
ANG=(15,25,35)
tA=np.load('t.npy'); ia_=np.searchsorted(tA,2.90-1e-6); n=138; tw=tA[ia_:ia_+n]
gi=np.searchsorted(t,2.90-1e-6)            # indice del eje global t (1.5-5 s) donde empieza la ventana
assert np.allclose(t[gi:gi+n],tw)
from scipy.ndimage import uniform_filter
H=uniform_filter(median_filter(np.load('horizonte_final.npy'),11),41,mode='nearest')
wells={'Poseidon-1':(800,167),'Poseidon-2':(476,114),'Boreas-1':(612,33),'Kronos-1':(30,500)}
shift_amarre={'Poseidon-1':4,'Poseidon-2':-16,'Kronos-1':-4,'Boreas-1':4}   # ms (amarre multipozo)
ni,nj=H.shape; dx,dy=18.75,12.5
vols3=['near_stack','mid_stack','far_stack']
DATA={v:np.load(f'{v}.npy',mmap_mode='r') for v in vols3}
def calibrar(ws_):
    ws=[];sig=[]
    for v,th in zip(vols,ANG):
        R={p:aki(pozos[p]['vp'],pozos[p]['vs'],pozos[p]['rho'],th) for p in names}
        w,s2=wav(R,ws_,v); ws.append(w); sig.append(s2)
    kvs=np.nanmedian(np.concatenate([(pozos[q]['vs']/pozos[q]['vp'])[pozos[q]['ok']]**2 for q in ws_]))
    Gm=operador(ws,ANG,kvs,n)
    resid=[]
    for q in ws_:
        L_=logs(q); mq=lfm([q],None); ok=pozos[q]['ok']&(t>=2.95)&(t<=3.40)
        resid.append(np.stack([L_[k][ok]-mq[k][ok] for k in range(3)],1))
    C3=np.cov(np.concatenate(resid).T); Cm=np.kron(C3,toeplitz(np.exp(-np.arange(n)*4.0/12)))
    Ce=np.diag(np.concatenate([np.full(n,s) for s in sig]))
    K=Cm@Gm.T@np.linalg.inv(Gm@Cm@Gm.T+Ce); return Gm.astype(np.float32),K.astype(np.float32)
def lfm_pozos(ws_):
    """LFM de cada pozo en el eje global t, con su desplazamiento de amarre, extendido con el promedio."""
    m_all=lfm(names,None); out={}
    for p in ws_:
        mp=lfm([p],None); ok=pozos[p]['ok']; lo,hi=t[ok][0],t[ok][-1]
        out[p]=[uniform_filter1d(np.where((t>=lo)&(t<=hi),a,b),30) for a,b in zip(mp,m_all)]
        k=shift_amarre[p]/4.0
        out[p]=[np.interp(np.arange(t.size)-k,np.arange(t.size),x) for x in out[p]]
    return out
def m0_traza(LF,ws_,i,j):
    num=[0,0,0]; den=0
    for p in ws_:
        wi,wj=wells[p]; d2=((i-wi)*dx)**2+((j-wj)*dy)**2+500.**2; lam=1/d2
        s=(H[i,j]-H[wi,wj])/0.004
        for k in range(3): num[k]=num[k]+lam*np.interp(np.arange(gi,gi+n)-s,np.arange(t.size),LF[p][k])
        den+=lam
    return np.concatenate([x/den for x in num])
cc=lambda x,y: np.corrcoef(x,y)[0,1]
# ---------------- validacion LOO en los pozos (modo area) ----------------
print('== validacion ciega en el area (LFM, ondiculas y a priori sin el pozo) ==')
from scipy.ndimage import uniform_filter1d as uf
for p in names:
    tr=[q for q in names if q!=p]; Gm,K=calibrar(tr); LF=lfm_pozos(tr)
    i,j=wells[p]; m0=m0_traza(LF,tr,i,j)
    d=np.concatenate([np.asarray(DATA[v][i-1:i+2,j-1:j+2,ia_:ia_+n]).mean((0,1)) for v in vols3])
    # el pozo ciego se compara en su propio tiempo: aplicar su desplazamiento de amarre a sus perfiles
    m=m0+K@(d-Gm@m0); Lb=logs(p); kb=shift_amarre[p]/4.0
    Lb=[np.interp(np.arange(t.size)-kb,np.arange(t.size),np.where(np.isfinite(x),x,np.nan)) for x in Lb]
    ok=np.isfinite(Lb[0][gi:gi+n])&np.isfinite(Lb[1][gi:gi+n])
    band=lambda x: uf(np.where(np.isfinite(x),x,np.nanmean(x)),3)
    rz=cc((m[:n]-m0[:n])[ok],(band(Lb[0])[gi:gi+n]-m0[:n])[ok]); rs=cc((m[n:2*n]-m0[n:2*n])[ok],(band(Lb[1])[gi:gi+n]-m0[n:2*n])[ok])
    az=cc(m[:n][ok],band(Lb[0])[gi:gi+n][ok]); az0=cc(m0[:n][ok],band(Lb[0])[gi:gi+n][ok])
    print(f'  {p:11s} r relativo Zp {rz:+.2f} Zs {rs:+.2f} | r absoluto Zp inv {az:.2f} (LFM {az0:.2f}) | n={ok.sum()}')
# ---------------- inversion de produccion (4 pozos) ----------------
Gm,K=calibrar(names); LF=lfm_pozos(names)
outs={k:np.lib.format.open_memmap(f'{k}_area.npy',mode='w+',dtype=np.float32,shape=(ni,nj,n)) for k in ['Zp','Zs','rho']}
t0=time.time()
for i in range(ni):
    M0=np.stack([m0_traza(LF,names,i,j) for j in range(nj)],1)                     # (3n, nj)
    Dd=np.concatenate([np.asarray(DATA[v][i,:,ia_:ia_+n]).T for v in vols3],0)       # (3n, nj)
    Mp=M0+K@(Dd-Gm@M0)
    outs['Zp'][i]=np.exp(Mp[:n]).T; outs['Zs'][i]=np.exp(Mp[n:2*n]).T; outs['rho'][i]=np.exp(Mp[2*n:]).T
    if i%100==0: print(f'  inline {i}/{ni}  {time.time()-t0:.0f} s',flush=True)
for o in outs.values(): o.flush()
np.save('t_inv.npy',tw); print('listo',time.time()-t0)

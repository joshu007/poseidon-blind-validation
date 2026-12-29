# -*- coding: utf-8 -*-
"""AVO Poseidon - paso 3: mapas A, B, AxB (intervalo Plover), crossplot, seccion y amplitudes en el tope del reservorio."""
import os, numpy as np
from scipy.ndimage import median_filter, uniform_filter
H=os.path.dirname(os.path.abspath(__file__)); P=os.path.dirname(H); IA=f'{P}/inversion_area'
A=np.load(f'{H}/A_area.npy',mmap_mode='r'); B=np.load(f'{H}/B_area.npy',mmap_mode='r')
C=np.load(f'{H}/calibracion.npz'); g=C['g']; vols=['near_stack','mid_stack','far_stack']; TH=C['TH']
SGN=-1.0   # ondicula near con lobulo dominante negativo: +A = aumento de impedancia tras el cambio de signo
tA=np.load(f'{IA}/t.npy'); Hs=uniform_filter(median_filter(np.load(f'{IA}/horizonte_final.npy'),11),41,mode='nearest')
ni,nj,nt=A.shape
top=Hs+0.055; t0=np.clip(np.round((top-tA[0])/0.004).astype(int),0,nt-1); t1=np.clip(t0+20,0,nt)
mA=np.zeros((ni,nj),np.float32); mB=np.zeros_like(mA); mP=np.zeros_like(mA); minA=np.zeros_like(mA)
rng=np.random.default_rng(0); XA=[];XB=[]
for i in range(ni):
    a=SGN*np.asarray(A[i]); b=SGN*np.asarray(B[i])
    for j in range(nj):
        s=slice(t0[i,j],t1[i,j]); aa=a[j,s]; bb=b[j,s]
        if aa.size==0: continue
        mA[i,j]=aa.mean(); mB[i,j]=bb.mean(); mP[i,j]=np.mean(aa*bb*(aa<0)); minA[i,j]=aa.min()
    sel=rng.choice(nj,40,replace=False)
    for j in sel:
        s=slice(t0[i,j],t1[i,j]); XA+=list(a[j,s]); XB+=list(b[j,s])
wells={'Poseidon-1':(800,167),'Poseidon-2':(476,114),'Boreas-1':(612,33),'Kronos-1':(30,500)}
# amplitudes por stack en el tope del reservorio de Poseidon-1 (3.159 s + 4 ms de amarre), extremo negativo de A en +-12 ms
Dn={v:np.load(f'{IA}/{v}.npy',mmap_mode='r') for v in vols}
i,j=wells['Poseidon-1']; k0=int(round((3.163-tA[0])/0.004)); ks=np.arange(k0-3,k0+4)
aP1=SGN*np.asarray(A[i-1:i+2,j-1:j+2]).mean((0,1)); bP1=SGN*np.asarray(B[i-1:i+2,j-1:j+2]).mean((0,1))
kk=ks[np.argmin(aP1[ks])]
ampP1=np.array([SGN*np.asarray(Dn[v][i-1:i+2,j-1:j+2,kk]).mean()/g_ for v,g_ in zip(vols,g)])
print(f'P1 tope reservorio sismico: t={tA[kk]:.3f} s  A={aP1[kk]:.3f}  B={bP1[kk]:.3f}  amplitudes near/mid/far={np.round(ampP1,3)}')
# seccion Kronos-1 > Poseidon-2 > Boreas-1 > Poseidon-1
ruta=['Kronos-1','Poseidon-2','Boreas-1','Poseidon-1']; pts=[]
for a_,b_ in zip(ruta[:-1],ruta[1:]):
    (i0,j0),(i1,j1)=wells[a_],wells[b_]; L=int(max(abs(i1-i0),abs(j1-j0)))
    pts+=[(int(round(i0+(i1-i0)*s/L)),int(round(j0+(j1-j0)*s/L))) for s in range(L)]
pts.append(wells[ruta[-1]])
full=np.load(f'{IA}/full_stack_agc.npy',mmap_mode='r')
secF=np.array([np.asarray(full[p]) for p in pts]); secA=np.array([SGN*np.asarray(A[p]) for p in pts]); secB=np.array([SGN*np.asarray(B[p]) for p in pts])
pos=[0]; [pos.append(pos[-1]+int(max(abs(wells[b_][0]-wells[a_][0]),abs(wells[b_][1]-wells[a_][1])))) for a_,b_ in zip(ruta[:-1],ruta[1:])]
topsec=np.array([top[p] for p in pts])
XA=np.array(XA,np.float32); XB=np.array(XB,np.float32); m,c=np.polyfit(XA,XB,1)
print(f'crossplot intervalo Plover: n={XA.size}, tendencia de fondo B={m:.2f}A{c:+.4f}, corr={np.corrcoef(XA,XB)[0,1]:.2f}')
for p,(i,j) in wells.items(): print(f'  {p:11s} A medio {mA[i,j]:+.3f}  B medio {mB[i,j]:+.3f}  AxB(A<0) {mP[i,j]:+.4f}  pct AxB {np.mean(mP<=mP[i,j])*100:.0f}')
np.savez(f'{H}/atributos.npz',mA=mA,mB=mB,mP=mP,minA=minA,XA=XA,XB=XB,trend=np.array([m,c]),ampP1=ampP1,abP1=np.array([aP1[kk],bP1[kk]]),
         secF=secF,secA=secA,secB=secB,pos=np.array(pos),topsec=topsec,tA=tA,ruta=np.array(ruta),il0=2380,xl0=2170)

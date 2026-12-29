# -*- coding: utf-8 -*-
"""Correccion del experimento de desplazamiento del LFM de r1: np.roll pasaba las muestras del final de la ventana
al principio. Aqui el LFM se desplaza sobre el eje global t (1.5-5 s) ANTES de cortar la ventana. Se reporta tambien
la version con np.roll para comparar con r1."""
import os, numpy as np
R=os.getcwd(); IA=os.path.join(os.path.dirname(R),'inversion_area'); os.chdir(IA)
src=open('a5_inversion_area.py').read().split('# ---------------- validacion LOO')[0]
src=src.replace("return Gm.astype(np.float32),K.astype(np.float32)","return Gm.astype(np.float32),K.astype(np.float32),Cm")
exec(src)
HL=np.load(f'{R}/horizontes_loo.npz'); Hsm=lambda h: uniform_filter(median_filter(h,11),41,mode='nearest')
uf3=lambda x: uniform_filter1d(np.where(np.isfinite(x),x,np.nanmean(x)),3)
def puntajes(m,m0,Lb,ok):
    P=slice(0,n); lp=uf3(Lb[0])[gi:gi+n]; rel=lambda a,b_: cc(a[ok],b_[ok])
    return np.array([rel(m[P]-m0[P],lp-m0[P]),rel(m[P],lp),rel(m0[P],lp)])
def m0_traza_s(LF,ws_,i,j,s):
    num=[0,0,0]; den=0
    for p in ws_:
        wi,wj=wells[p]; lam=1/(((i-wi)*dx)**2+((j-wj)*dy)**2+500.**2); sh=(H[i,j]-H[wi,wj])/0.004
        for k in range(3): num[k]=num[k]+lam*np.interp(np.arange(gi,gi+n)-sh-s,np.arange(t.size),LF[p][k])
        den+=lam
    return np.concatenate([x/den for x in num])
out={}
for p in ['Poseidon-2','Kronos-1']:
    tr=[q for q in names if q!=p]; Gm,K,Cm=calibrar(tr); LF=lfm_pozos(tr)
    H=Hsm(HL[p.replace('-','_')]); globals()['H']=H
    i,j=wells[p]; m0=m0_traza(LF,tr,i,j)
    d=np.concatenate([np.asarray(DATA[v][i-1:i+2,j-1:j+2,ia_:ia_+n]).mean((0,1)) for v in vols3])
    Lb=logs(p); kb=shift_amarre[p]/4.0
    Lb=[np.interp(np.arange(t.size)-kb,np.arange(t.size),np.where(np.isfinite(x),x,np.nan)) for x in Lb]
    ok=np.isfinite(Lb[0][gi:gi+n])&np.isfinite(Lb[1][gi:gi+n])
    filas=[]
    for s in [-24,-12,-6,-3,0,3,6,12,24]:
        mr=np.concatenate([np.roll(m0[k*n:(k+1)*n],s) for k in range(3)]); a=puntajes(mr+K@(d-Gm@mr),mr,Lb,ok)
        mc=m0_traza_s(LF,tr,i,j,s); b=puntajes(mc+K@(d-Gm@mc),mc,Lb,ok)
        filas.append((s*4,)+tuple(a)+tuple(b))
    out[p]=np.array(filas)
    print(p,'n',ok.sum()); print('  ms | roll: relZp absZp absLFM | corregido: relZp absZp absLFM')
    for f in filas: print('  %+4d | %+.2f %+.2f %+.2f | %+.2f %+.2f %+.2f'%f)
np.save(f'{R}/r1c_lfm_shift.npy',out,allow_pickle=True)

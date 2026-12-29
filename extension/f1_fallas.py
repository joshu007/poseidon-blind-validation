# -*- coding: utf-8 -*-
"""Paso 2a: atributo de discontinuidad (1 - correlacion local maxima con vecinos, lag +-3 muestras) en la ventana 2.95-3.40 s,
grilla decimada ST=2. Segmentacion en bloques de falla."""
import numpy as np, time, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter, uniform_filter1d, median_filter, label, binary_dilation, distance_transform_edt
IA='../inversion_area'; t=np.load(f'{IA}/t.npy'); full=np.load(f'{IA}/full_stack_agc.npy',mmap_mode='r'); ni,nj,nt=full.shape; ST=2
gi=np.arange(0,ni,ST); gj=np.arange(0,nj,ST); NI,NJ=len(gi),len(gj)
D=np.zeros((NI,NJ,nt),np.float32)
for ii,i in enumerate(gi): D[ii]=np.asarray(full[i,gj,:])
a=np.searchsorted(t,2.95); b=np.searchsorted(t,3.40); W=11  # 44 ms
def corr_dir(X,Y):
    best=np.full(X.shape[:2]+(b-a,),-1.0,np.float32)
    for L in range(-3,4):
        Ys=np.roll(Y,L,axis=2)
        num=uniform_filter1d(X*Ys,W,axis=2); den=np.sqrt(uniform_filter1d(X*X,W,axis=2)*uniform_filter1d(Ys*Ys,W,axis=2))+1e-9
        best=np.maximum(best,(num/den)[:,:,a:b])
    return np.median(best,axis=2)
t0=time.time()
ci=np.ones((NI,NJ),np.float32); cj=np.ones((NI,NJ),np.float32)
ci[:-1]=corr_dir(D[:-1],D[1:]); cj[:,:-1]=corr_dir(D[:,:-1],D[:,1:])
c=np.minimum(ci,cj); c[1:]=np.minimum(c[1:],ci[:-1]); c[:,1:]=np.minimum(c[:,1:],cj[:,:-1])
disc=median_filter(1-c,3)
print(f'discontinuidad: {time.time()-t0:.0f} s; p50 {np.percentile(disc,50):.3f} p90 {np.percentile(disc,90):.3f} p97 {np.percentile(disc,97):.3f}')
np.save('discontinuidad.npy',disc)
wells={'Poseidon-1':(800,167),'Poseidon-2':(476,114),'Boreas-1':(612,33),'Kronos-1':(30,500)}
fig,ax=plt.subplots(1,2,figsize=(13,9))
ax[0].imshow(disc.T,origin='lower',cmap='gray_r',vmax=np.percentile(disc,98),aspect=1.5)
H=np.load(f'{IA}/horizonte_final.npy')[::ST,::ST]; ax[1].imshow(H.T,origin='lower',cmap='jet',aspect=1.5)
for A in ax:
    for p,(i,j) in wells.items(): A.plot(i/ST,j/ST,'r^'); A.text(i/ST,j/ST+3,p,color='r',fontsize=8)
ax[0].set_title('discontinuidad 2.95-3.40 s'); ax[1].set_title('horizonte seguido original')
plt.tight_layout(); plt.savefig('fig_discontinuidad.png',dpi=110); print('ok')

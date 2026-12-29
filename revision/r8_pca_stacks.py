# -*- coding: utf-8 -*-
"""Revision 2: componentes principales de los tres stacks escalados en el intervalo Plover (prueba independiente de los angulos)."""
import os, numpy as np
from scipy.ndimage import median_filter, uniform_filter
R=os.path.dirname(os.path.abspath(__file__)); P=os.path.dirname(R); IA=f'{P}/inversion_area'
g=np.load(f'{P}/avo/calibracion.npz')['g']; vols=['near_stack','mid_stack','far_stack']
D={v:np.load(f'{IA}/{v}.npy',mmap_mode='r') for v in vols}; tA=np.load(f'{IA}/t.npy')
Hs=uniform_filter(median_filter(np.load(f'{IA}/horizonte_final.npy'),11),41,mode='nearest'); ni,nj,nt=D['near_stack'].shape
t0=np.clip(np.round((Hs+0.055-tA[0])/0.004).astype(int),0,nt-1)
X=[]
rng=np.random.default_rng(3)
for i in range(0,ni,3):
    blk=np.stack([np.asarray(D[v][i])/g_ for v,g_ in zip(vols,g)],-1)
    for j in rng.choice(nj,30,replace=False):
        a=t0[i,j]; X.append(blk[j,a:a+20])
X=np.concatenate(X); C=np.cov(X.T); w,V=np.linalg.eigh(C); w=w[::-1]; V=V[:,::-1]
print('fraccion de varianza PC1/PC2/PC3:',np.round(w/w.sum(),3)); print('PC1',np.round(V[:,0],2),'PC2',np.round(V[:,1],2),'PC3',np.round(V[:,2],2))
cc=np.corrcoef(X.T); print('correlacion near-mid, near-far, mid-far:',round(cc[0,1],2),round(cc[0,2],2),round(cc[1,2],2))

# -*- coding: utf-8 -*-
"""Revision 2: incertidumbre angular permanente. Rejilla amplia de angulos (near 5-20, mid 15-30, far 25-45, ordenados)
para la inversion en pozos (puntajes relativos) y para el AVO (A/B ciegos en pozos)."""
import os, sys, itertools, numpy as np
R=os.path.dirname(os.path.abspath(__file__)); P=os.path.dirname(R); os.chdir(f'{P}/inversion'); sys.argv=['x','15,25,35']
exec(open(f'{R}/r3_sensibilidad.py').read().split("variantes=[")[0])
grid=[(n,m,f) for n in (5,10,15,20) for m in (15,20,25,30) for f in (25,30,35,40,45) if m>=n+5 and f>=m+5]
filas=[]
for ang in grid:
    o=correr(ang=ang); filas.append((ang,o))
A=np.array([[o[p][k] for p in ('Poseidon-2','Kronos-1') for k in range(3)] for _,o in filas])
lab=['P2 Zp','P2 Zs','P2 VpVs','K Zp','K Zs','K VpVs']
print(f'{len(grid)} juegos de angulos (near 5-20, mid 15-30, far 25-45)')
for k,l in enumerate(lab): print(f'  {l:8s} min {A[:,k].min():+.2f}  max {A[:,k].max():+.2f}  mediana {np.median(A[:,k]):+.2f}')
np.save(f'{R}/r5_angulos.npy',np.array(filas,dtype=object),allow_pickle=True)

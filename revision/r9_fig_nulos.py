# -*- coding: utf-8 -*-
"""Figura: distribuciones nulas (2000 trazas, misma busqueda de desplazamiento) y puntaje ciego en Poseidon-2 y Kronos-1."""
import os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=os.path.dirname(os.path.abspath(__file__)); N=np.load(f'{R}/r6_nulos.npz'); res=np.load(f'{R}/r6_area.npy',allow_pickle=True).item()
plt.rcParams.update({'font.size':7.5})
fig,ax=plt.subplots(2,2,figsize=(3.5,3.4),sharey='row')
for c,p in enumerate(['Poseidon-2','Kronos-1']):
    nul=N[p.replace('-','_')]; r=res[p]
    for k,(lab,col) in enumerate([('relative $Z_P$','#1f5fa8'),('relative $Z_S$','#3a8f4b')]):
        A=ax[k,c]; A.hist(nul[:,k],bins=40,range=(-0.8,0.8),color='#bbb',edgecolor='white')
        A.axvline(r['real'][k],color='#c8553d',lw=2); A.axvline(r['p90'][k],color='k',ls='--',lw=1)
        A.set_title(f'({"abcd"[2*k+c]}) {p}, {lab}',fontsize=7.5)
        A.text(0.03,0.95,f"$r$ = {r['real'][k]:.2f}\n$p$ = {r['pe'][k]:.4f}",transform=A.transAxes,va='top',fontsize=7)
        A.set_xticks([-0.5,0,0.5])
        A.set_xlabel('correlation'); 
        if c==0: A.set_ylabel('null traces')
plt.tight_layout(); plt.savefig(f'{R}/fig_null_distributions_en.png',dpi=300); print('ok')

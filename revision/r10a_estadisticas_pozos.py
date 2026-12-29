# -*- coding: utf-8 -*-
"""Estadisticas de los pozos reales para parametrizar el experimento sintetico (Sigma, desviaciones de baja frecuencia, autocorrelacion)."""
import os, sys, numpy as np
R=os.path.dirname(os.path.abspath(__file__)); P=os.path.dirname(R); sys.path.insert(0,f'{P}/inversion'); os.chdir(f'{P}/inversion')
from datos_pozos import cargar, t
from scipy.ndimage import uniform_filter1d
pozos=cargar(); res=[]; lows=[]
for p,d in pozos.items():
    L=[np.log(d['vp']*d['rho']),np.log(d['vs']*d['rho']),np.log(d['rho'])]; ok=d['ok']&(t>=2.95)&(t<=3.40)
    Ls=[uniform_filter1d(np.interp(np.arange(t.size),np.where(np.isfinite(x))[0],x[np.isfinite(x)]),30) for x in L]
    res.append(np.stack([L[k][ok]-Ls[k][ok] for k in range(3)],1)); lows.append(np.stack([Ls[k][ok] for k in range(3)],1))
    r=res[-1][:,0]; print(p,'n',ok.sum(),'lag1 autocorr resid lnZp %.2f'%np.corrcoef(r[:-1],r[1:])[0,1])
S=np.cov(np.concatenate(res).T); print('Sigma:\n',np.round(S,5)); sd=np.sqrt(np.diag(S)); print('corr:\n',np.round(S/np.outer(sd,sd),2))
mu=[l.mean(0) for l in lows]; print('medias LF por pozo (lnZp,lnZs,lnrho):',np.round(np.array(mu),3)); print('std entre pozos de la media LF:',np.round(np.std(mu,0),3))
print('std temporal de la LF (por pozo, lnZp):',[round(float(l[:,0].std()),3) for l in lows])
np.save(f'{R}/r10_sigma.npy',S)

# -*- coding: utf-8 -*-
"""Revision: sensibilidad de la inversion en pozos (cubos) a angulos (apertura), corte del LFM, L, Ce, Sigma diagonal y rango de desplazamiento."""
import os, sys, numpy as np
R=os.path.dirname(os.path.abspath(__file__)); P=os.path.dirname(R); os.chdir(f'{P}/inversion'); sys.argv=['x','15,25,35']
full=open('paso2_inversion.py').read(); top=full.split('# ---------- validacion ciega ----------')[0]
exec(top)
f_lfm=top[top.index('def lfm'):top.index('# ---------- operador')]; f_inv=top[top.index('def invertir'):]
uf3=lambda x: uniform_filter1d(np.where(np.isfinite(x),x,np.nanmean(x)),3)
def correr(ang=(15,25,35),corte=120,L=12,ce=1.0,diag=False,rng_=4):
    fl=f_lfm.replace('f_corte_ms=120',f'f_corte_ms={corte}')
    fi=f_inv.replace('Ce=np.diag(np.concatenate([np.full(n,s) for s in sig]))',f'Ce={ce}*np.diag(np.concatenate([np.full(n,s) for s in sig]))').replace('range(-4,5)',f'range(-{rng_},{rng_+1})')
    if diag: fi=fi.replace('C3=np.cov(np.concatenate(resid).T)','C3=np.diag(np.diag(np.cov(np.concatenate(resid).T)))')
    exec(fl,globals()); exec(fi,globals()); out={}
    for blind in names:
        tr=[q for q in names if q!=blind]; r=invertir(blind,tr,ang,lcorr_ms=L); a,b=r['a'],r['b']; Lb=logs(blind); ok=pozos[blind]['ok'][a:b]
        m0P,m0S,_=r['m0']; lp,ls=uf3(Lb[0][a:b]),uf3(Lb[1][a:b])
        c=lambda x,y: np.corrcoef(x[ok],y[ok])[0,1]
        out[blind]=(c(r['LP']-m0P,lp-m0P),c(r['LS']-m0S,ls-m0S),c((r['LP']-r['LS'])-(m0P-m0S),(lp-ls)-(m0P-m0S)),r['shift'])
    return out
variantes=[('base 15/25/35',{}),('apertura 10/25/40',dict(ang=(10,25,40))),('apertura 18/25/32',dict(ang=(18,25,32))),
           ('LFM 60 ms',dict(corte=60)),('LFM 240 ms',dict(corte=240)),('L = 4 ms',dict(L=4)),('L = 24 ms',dict(L=24)),
           ('Ce x 0.25',dict(ce=0.25)),('Ce x 4',dict(ce=4.0)),('Sigma diagonal',dict(diag=True)),('desplazamiento +-32 ms',dict(rng_=8)),('sin desplazamiento',dict(rng_=0))]
tab=[]
for nom,kw in variantes:
    o=correr(**kw); tab.append((nom,o))
    print(f'{nom:24s} '+' | '.join(f"{p.replace('Poseidon','P')}: Zp {o[p][0]:+.2f} Zs {o[p][1]:+.2f} VpVs {o[p][2]:+.2f} sh {o[p][3]:+d}" for p in names))
np.save(f'{R}/r3_sensibilidad.npy',np.array(tab,dtype=object),allow_pickle=True)

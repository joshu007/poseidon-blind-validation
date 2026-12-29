# -*- coding: utf-8 -*-
"""Revision 2: prueba sintetica del efecto de angulos equivocados. Se generan stacks sinteticos con angulos 'verdaderos'
y ruido, y se invierten suponiendo 15/25/35. Puntajes relativos contra los perfiles verdaderos (pozos en modo cubo, LOO)."""
import os, sys, numpy as np
R=os.path.dirname(os.path.abspath(__file__)); P=os.path.dirname(R); os.chdir(f'{P}/inversion'); sys.argv=['x','15,25,35']
exec(open(f'{R}/r3_sensibilidad.py').read().split("variantes=[")[0])
tt=np.arange(-60,61,4)/1000; f0=22; ric=(1-2*(np.pi*f0*tt)**2)*np.exp(-(np.pi*f0*tt)**2)
def fijar(true_ang,nr,seed):
    rng=np.random.default_rng(seed); SY={}
    for p in names:
        for v,th in zip(vols,true_ang):
            s=np.convolve(np.nan_to_num(aki(pozos[p]['vp'],pozos[p]['vs'],pozos[p]['rho'],th)),ric,'same')
            a,b=win[p]; sd=np.std(s[a:b]); noise=np.convolve(rng.standard_normal(s.size),ric,'same'); noise*=nr*sd/np.std(noise[a:b])
            SY[(p,v)]=s+noise
    globals()['tr_pozo']=lambda p,v: SY[(p,v)]
casos=[(15,25,35),(10,20,30),(20,30,40),(10,25,40),(5,20,45),(20,27,34)]
print('angulos verdaderos | ruido/senal | media(5 realizaciones) P2 Zp Zs VpVs | Kronos Zp Zs VpVs')
out=[]
for nr in (0.3,1.0):
    for ta in casos:
        acc=[]
        for sd in range(5):
            fijar(ta,nr,100+sd); o=correr(ang=(15,25,35)); acc.append([o[p][k] for p in ('Poseidon-2','Kronos-1') for k in range(3)])
        m=np.mean(acc,0); out.append((nr,ta)+tuple(m)); print(f'{str(ta):14s} {nr:.1f} | '+' '.join(f'{v:+.2f}' for v in m))
# referencia: angulos verdaderos = supuestos y sin ruido
fijar((15,25,35),0.0,1); o=correr(ang=(15,25,35)); print('sin ruido, angulos correctos:',{p:tuple(round(x,2) for x in o[p][:3]) for p in ('Poseidon-2','Kronos-1')})
np.save(f'{R}/r7_sintetico.npy',np.array(out,dtype=object))

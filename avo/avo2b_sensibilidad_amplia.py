# -*- coding: utf-8 -*-
"""AVO Poseidon - paso 2b: respuesta AVO a escala sismica en Poseidon-1, in situ (gas) vs sustituido a salmuera (Gassmann)."""
import os, numpy as np
H=os.path.dirname(os.path.abspath(__file__)); P=os.path.dirname(H)
exec(open(f'{H}/avo_comun.py').read())
from datos_pozos import to_time
Dp=np.load(f'{P}/amarre_poseidon1/amarre_poseidon1.npz'); z=Dp['z']; vp=Dp['vp'].copy(); vs=Dp['vs'].copy(); rho=Dp['rho'].copy(); gr=Dp['gr']
Kmin,rmin=36.6e9,2650.; Sw=0.365; Kb,rb=2.9e9,1000.; Kg,rg=0.12e9,300.
Kfl_in=1/(Sw/Kb+(1-Sw)/Kg); rfl_in=Sw*rb+(1-Sw)*rg
res=(z>=4798.4)&(z<5079)&np.isfinite(vp+vs+rho+gr); phid=(rmin-rho*1000)/(rmin-rfl_in); sand=res&(gr<=110)&(phid>=0.02)
r=rho[sand]*1000; phi=np.clip(phid[sand],0.01,0.35); mu=r*vs[sand]**2; Ks=r*vp[sand]**2-4/3*mu
Kd=(Ks*(phi*Kmin/Kfl_in+1-phi)-Kmin)/(phi*Kmin/Kfl_in+Ks/Kmin-1-phi); ok=(Kd>0)&(Kd<Kmin)
Kbr=Kd+(1-Kd/Kmin)**2/(phi/Kb+(1-phi)/Kmin-Kd/Kmin**2); rbn=r+phi*(rb-rfl_in)
idx=np.where(sand)[0][ok]
vpB,vsB,rhoB=vp.copy(),vs.copy(),rho.copy()
vpB[idx]=np.sqrt((Kbr[ok]+4/3*mu[ok])/rbn[ok]); vsB[idx]=np.sqrt(mu[ok]/rbn[ok]); rhoB[idx]=rbn[ok]/1000
tb=to_time(Dp['twt'],vpB,vsB,rhoB); p='Poseidon-1'; dg=pozos[p]
for kx in ('vp','vs','rho'):
    m=~np.isfinite(tb[kx]); tb[kx][m]=dg[kx][m]
    m2=~np.isfinite(tb[kx])&np.isfinite(dg[kx]); tb[kx][m2]=dg[kx][m2]
Ab,Bb,_=AB_logs(tb)
k=int(round((3.152-t[0])/0.004)); ks=np.arange(k-3,k+4)
syn=lambda r_: -np.roll(np.convolve(r_,wn,'same'),sh[p])
ang=np.arange(0,41,1.)
gA,gB=syn(R[p]['A']),syn(R[p]['B']); bA,bB=syn(Ab),syn(Bb)
i=ks[np.argmin(gA[ks])]
cg=gA[i]+gB[i]*np.sin(np.deg2rad(ang))**2; cb=bA[i]+bB[i]*np.sin(np.deg2rad(ang))**2
print(f'escala sismica, t={t[i]:.3f} s | in situ (gas): A={gA[i]:.3f} B={gB[i]:.3f} | salmuera: A={bA[i]:.3f} B={bB[i]:.3f}')
print('amplitud 15/25/35:',' gas',np.round([gA[i]+gB[i]*v for v in s2],3),' salmuera',np.round([bA[i]+bB[i]*v for v in s2],3))
print(f'cambio por fluido en el tope: dA={gA[i]-bA[i]:+.3f}  dB={gB[i]-bB[i]:+.3f}; muestras sustituidas {ok.sum()} ({ok.sum()*0.1524:.1f} m)')
tt=t[i-25:i+40]
np.savez(f'{H}/sintetico_P1_amplio.npz',ang=ang,cg=cg,cb=cb,abg=np.array([gA[i],gB[i]]),abb=np.array([bA[i],bB[i]]),tpk=t[i],
  tt=tt,gA=gA[i-25:i+40],gB=gB[i-25:i+40],bA=bA[i-25:i+40],bB=bB[i-25:i+40])

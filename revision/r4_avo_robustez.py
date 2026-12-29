# -*- coding: utf-8 -*-
"""Revision: robustez del resultado AVO de Poseidon-1 a propiedades de fluidos, mezcla (uniforme/parche), mineral, seleccion de arena y ventana del sello."""
import os, itertools, numpy as np
R=os.path.dirname(os.path.abspath(__file__)); P=os.path.dirname(R); os.chdir(f'{P}/inversion')
exec(open(f'{P}/avo/avo_comun.py').read().replace("H=os.path.dirname(os.path.abspath(__file__)); P=os.path.dirname(H)",f"H='{P}/avo'; P='{P}'"))
from datos_pozos import to_time
Dp=np.load(f'{P}/amarre_poseidon1/amarre_poseidon1.npz'); z=Dp['z']; vp0=Dp['vp']; vs0=Dp['vs']; rho0=Dp['rho']; gr=Dp['gr']
p='Poseidon-1'; k=int(round((3.152-t[0])/0.004)); ks=np.arange(k-3,k+4)
syn=lambda r_: -np.roll(np.convolve(r_,wn,'same'),sh[p])
gA,gB=syn(R[p]['A']),syn(R[p]['B']); i0=ks[np.argmin(gA[ks])]
def caso(Kg=0.12e9,rg=300.,Kb=2.9e9,rb=1000.,Sw=0.365,Kmin=36.6e9,mezcla='uniforme',arena='estricta'):
    rmin=2650.
    Kfl=(1/(Sw/Kb+(1-Sw)/Kg)) if mezcla=='uniforme' else (Sw*Kb+(1-Sw)*Kg); rfl=Sw*rb+(1-Sw)*rg
    res=(z>=4798.4)&(z<5079)&np.isfinite(vp0+vs0+rho0+gr); phid=(rmin-rho0*1000)/(rmin-rfl)
    sel={'estricta':(gr<=75)&(phid>=0.06),'amplia':(gr<=110)&(phid>=0.02),'sin_corte':phid>=0.01}[arena]; sand=res&sel
    r=rho0[sand]*1000; phi=np.clip(phid[sand],0.01,0.35); mu=r*vs0[sand]**2; Ks=r*vp0[sand]**2-4/3*mu
    Kd=(Ks*(phi*Kmin/Kfl+1-phi)-Kmin)/(phi*Kmin/Kfl+Ks/Kmin-1-phi); ok=(Kd>0)&(Kd<Kmin)
    Kbr=Kd+(1-Kd/Kmin)**2/(phi/Kb+(1-phi)/Kmin-Kd/Kmin**2); rbn=r+phi*(rb-rfl)
    idx=np.where(sand)[0][ok]; vp,vs,rho=vp0.copy(),vs0.copy(),rho0.copy()
    vp[idx]=np.sqrt((Kbr[ok]+4/3*mu[ok])/rbn[ok]); vs[idx]=np.sqrt(mu[ok]/rbn[ok]); rho[idx]=rbn[ok]/1000
    tb=to_time(Dp['twt'],vp,vs,rho)
    for kx in ('vp','vs','rho'):
        m=~np.isfinite(tb[kx]); tb[kx][m]=pozos[p][kx][m]
    Ab,Bb,_=AB_logs(tb); bA,bB=syn(Ab),syn(Bb)
    dvp=np.median(vp[idx]/vp0[idx]-1)
    return gA[i0]-bA[i0], gB[i0]-bB[i0], ok.sum()*0.1524, dvp
base=caso(); print(f'base: dA={base[0]:+.4f} dB={base[1]:+.4f} arena {base[2]:.1f} m, dVp(brine) {100*base[3]:+.1f}%')
filas=[]
for Kg,rg,Kb,Sw,Kmin,mez,ar in itertools.product([0.05e9,0.12e9,0.4e9],[200.,300.,400.],[2.5e9,2.9e9,3.5e9],[0.2,0.365,0.5],[30e9,36.6e9],['uniforme','parche'],['estricta','amplia','sin_corte']):
    d=caso(Kg,rg,Kb,1000.,Sw,Kmin,mez,ar); filas.append((Kg,rg,Kb,Sw,Kmin,mez,ar)+d)
F=np.array([f[7:] for f in filas],float)
print(f'{len(filas)} combinaciones: dA en [{F[:,0].min():+.4f}, {F[:,0].max():+.4f}], dB en [{F[:,1].min():+.4f}, {F[:,1].max():+.4f}]; |dA|/|A| max {abs(F[:,0]).max()/abs(gA[i0])*100:.1f}%; dVp brine {100*F[:,3].min():+.1f}..{100*F[:,3].max():+.1f}%')
j=np.argmax(abs(F[:,0])); print('caso de maximo efecto:',filas[j][:7])
# ventana del sello para la respuesta de interfaz (ar estricta, base)
Kmin,rmin=36.6e9,2650.; Sw=0.365; Kb,rb=2.9e9,1000.; Kg,rg=0.12e9,300.; Kfl=1/(Sw/Kb+(1-Sw)/Kg); rfl=Sw*rb+(1-Sw)*rg
res=(z>=4798.4)&(z<5079)&np.isfinite(vp0+vs0+rho0+gr); phid=(rmin-rho0*1000)/(rmin-rfl); sand=res&(gr<=75)&(phid>=0.06)
r=rho0[sand]*1000; phi=np.clip(phid[sand],0.01,0.35); mu=r*vs0[sand]**2; Ks=r*vp0[sand]**2-4/3*mu
Kd=(Ks*(phi*Kmin/Kfl+1-phi)-Kmin)/(phi*Kmin/Kfl+Ks/Kmin-1-phi); ok=(Kd>0)&(Kd<Kmin)
Kbr=Kd+(1-Kd/Kmin)**2/(phi/Kb+(1-phi)/Kmin-Kd/Kmin**2); rbn=r+phi*(rb-rfl)
gas=dict(vp=np.median(vp0[sand][ok]),vs=np.median(vs0[sand][ok]),rho=np.median(r[ok])/1000)
bri=dict(vp=np.median(np.sqrt((Kbr[ok]+4/3*mu[ok])/rbn[ok])),vs=np.median(np.sqrt(mu[ok]/rbn[ok])),rho=np.median(rbn[ok])/1000)
def AB(u,l):
    vp_,vs_,ro=[(u[q]+l[q])/2 for q in ('vp','vs','rho')]; dvp,dvs,dro=[l[q]-u[q] for q in ('vp','vs','rho')]; kk=(vs_/vp_)**2
    return 0.5*(dvp/vp_+dro/ro), 0.5*dvp/vp_-2*kk*(2*dvs/vs_+dro/ro)
cl=lambda A_,B_: 'I' if A_>0.02 else ('II' if A_>-0.02 else ('III' if B_<0 else 'IV'))
for wnd in (10,30,60):
    cap=(z>=4798.4-wnd)&(z<4798.4)&np.isfinite(vp0+vs0+rho0); u=dict(vp=np.nanmedian(vp0[cap]),vs=np.nanmedian(vs0[cap]),rho=np.nanmedian(rho0[cap]))
    a1,b1=AB(u,gas); a2,b2=AB(u,bri); print(f'sello {wnd} m (Vp {u["vp"]:.0f}, Vs {u["vs"]:.0f}, rho {u["rho"]:.2f}, GR {np.nanmedian(gr[cap]):.0f}): gas A={a1:+.3f} B={b1:+.3f} clase {cl(a1,b1)} | salmuera A={a2:+.3f} B={b2:+.3f} clase {cl(a2,b2)}')
# estatica near-far en los pozos
for q in names:
    a,b=win[q]; x=tr(q,'near_stack')[a:b]; y=tr(q,'far_stack')[a:b]
    lags=range(-5,6); c=[np.corrcoef(np.roll(y,l),x)[0,1] for l in lags]; print(f'{q:11s} retraso far-near que maximiza r: {4*list(lags)[int(np.argmax(c))]:+d} ms (r={max(c):.2f}, r0={c[5]:.2f})')

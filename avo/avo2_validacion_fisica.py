# -*- coding: utf-8 -*-
"""AVO Poseidon - paso 2: validacion ciega de A/B en pozos (LOO + trazas nulas) y fisica de rocas/Gassmann en Poseidon-1."""
import os, numpy as np
H=os.path.dirname(os.path.abspath(__file__)); P=os.path.dirname(H)
exec(open(f'{H}/avo_comun.py').read())
X=np.stack([np.ones(3),s2],1); Pinv=np.linalg.pinv(X)
def calib(train):
    Am=np.zeros((NW,NW)); y=np.zeros(NW)
    for p in train:
        a,b=win[p]; M=G(np.roll(R[p]['th'][15.],sh[p]),a,b); Am+=M.T@M; y+=M.T@tr(p,'near_stack')[a:b]
    tap=np.hanning(NW+2)[1:-1]; w_=solve(Am+0.1*np.trace(Am)/NW*np.diag(1/tap**2),y); w_=w_/np.abs(w_).max()
    gg=[]
    for v,th in zip(vols,TH):
        num=den=0
        for p in train:
            a,b=win[p]; sy=np.roll(np.convolve(R[p]['th'][th],w_,'same'),sh[p])[a:b]; s=tr(p,v)[a:b]; num+=s@sy; den+=sy@sy
        gg.append(num/den)
    return w_,np.array(gg)
offs=[(0,0),(0,60),(60,0),(60,60),(0,30),(60,30),(30,0),(30,60)]
rows=[]
for p in names:
    w_,gg=calib([q for q in names if q!=p]); a,b=win[p]
    synA=np.roll(np.convolve(R[p]['A'],w_,'same'),sh[p])[a:b]; synB=np.roll(np.convolve(R[p]['B'],w_,'same'),sh[p])[a:b]
    def ab(i,j):
        d=np.stack([S[p][v][i,j]/g_ for v,g_ in zip(vols,gg)],-1); return d@Pinv.T
    abw=np.stack([ab(i,j) for i in (29,30,31) for j in (29,30,31)]).mean(0)
    rA,rB=cc(abw[a:b,0],synA),cc(abw[a:b,1],synB)
    nA=[cc(ab(i,j)[a:b,0],synA) for i,j in offs]; nB=[cc(ab(i,j)[a:b,1],synB) for i,j in offs]
    rows.append((p,(b-a)*4,rA,np.percentile(nA,90),rB,np.percentile(nB,90)))
    print(f'{p:11s} ventana {(b-a)*4} ms | A ciego r={rA:.2f} (nulo p90 {np.percentile(nA,90):.2f}) | B ciego r={rB:.2f} (nulo p90 {np.percentile(nB,90):.2f})')
np.save(f'{H}/validacion_AB.npy',np.array(rows,dtype=object))
# ---------------- fisica de rocas Poseidon-1 (profundidad) ----------------
Dp=np.load(f'{P}/amarre_poseidon1/amarre_poseidon1.npz'); z=Dp['z']; vp=Dp['vp']; vs=Dp['vs']; rho=Dp['rho']; gr=Dp['gr']
top=4798.4
cap=(z>=top-30)&(z<top)&np.isfinite(vp+vs+rho); res=(z>=top)&(z<5079)&np.isfinite(vp+vs+rho+gr)
Kmin,rmin=36.6e9,2650.; Sw=0.365; Kb,rb=2.9e9,1000.; Kg,rg=0.12e9,300.
Kfl_in=1/(Sw/Kb+(1-Sw)/Kg); rfl_in=Sw*rb+(1-Sw)*rg
grc=75.; phid=(rmin-rho*1000)/(rmin-rfl_in); sand=res&(gr<=grc)&(phid>=0.06)
r=rho[sand]*1000; Vp=vp[sand]; Vs=vs[sand]
phi=np.clip((rmin-r)/(rmin-rfl_in),0.01,0.35)
mu=r*Vs**2; Ksat=r*Vp**2-4/3*mu
def kdry(Ks,Kf,ph): return (Ks*(ph*Kmin/Kf+1-ph)-Kmin)/(ph*Kmin/Kf+Ks/Kmin-1-ph)
def ksat(Kd,Kf,ph): return Kd+(1-Kd/Kmin)**2/(ph/Kf+(1-ph)/Kmin-Kd/Kmin**2)
Kd=kdry(Ksat,Kfl_in,phi); okd=(Kd>0)&(Kd<Kmin)
rb_=r+phi*(rb-rfl_in); Kbr=ksat(Kd,Kb,phi); Vpb=np.sqrt((Kbr+4/3*mu)/rb_); Vsb=np.sqrt(mu/rb_)
def prom(x,m=okd): return np.nanmedian(x[m])
gas=dict(vp=prom(Vp),vs=prom(Vs),rho=prom(r)/1000); bri=dict(vp=prom(Vpb),vs=prom(Vsb),rho=prom(rb_)/1000)
sh_=dict(vp=np.nanmedian(vp[cap]),vs=np.nanmedian(vs[cap]),rho=np.nanmedian(rho[cap]))
def ar(u,l,th):
    th=np.deg2rad(th); vp_,vs_,ro=[(u[k]+l[k])/2 for k in ('vp','vs','rho')]; dvp,dvs,dro=[l[k]-u[k] for k in ('vp','vs','rho')]; k=(vs_/vp_)**2
    return 0.5*(1-4*k*np.sin(th)**2)*dro/ro+0.5/np.cos(th)**2*dvp/vp_-4*k*np.sin(th)**2*dvs/vs_
def AB(u,l):
    vp_,vs_,ro=[(u[k]+l[k])/2 for k in ('vp','vs','rho')]; dvp,dvs,dro=[l[k]-u[k] for k in ('vp','vs','rho')]; k=(vs_/vp_)**2
    return 0.5*(dvp/vp_+dro/ro), 0.5*dvp/vp_-2*k*(2*dvs/vs_+dro/ro)
def clase(A,B): return 'I' if A>0.02 else ('II' if A>-0.02 else ('III' if B<0 else 'IV'))
Ag,Bg=AB(sh_,gas); Ab,Bb=AB(sh_,bri)
print('cap (30 m sobre el tope):',{k:round(v,3) for k,v in sh_.items()})
print('arena gas in situ:',{k:round(v,3) for k,v in gas.items()},'VpVs',round(gas['vp']/gas['vs'],3))
print('arena salmuera (Gassmann):',{k:round(v,3) for k,v in bri.items()},'VpVs',round(bri['vp']/bri['vs'],3))
print(f'porosidad mediana {np.median(phi[okd]):.3f}, n={okd.sum()} muestras de arena (GR<= {grc:.0f} API)')
print(f'gas: A={Ag:.3f} B={Bg:.3f} clase {clase(Ag,Bg)} | salmuera: A={Ab:.3f} B={Bb:.3f} clase {clase(Ab,Bb)}')
np.savez(f'{H}/fisica_rocas_P1.npz',phi=phi[okd],vpvs_gas=(Vp/Vs)[okd],vpvs_bri=(Vpb/Vsb)[okd],zp_gas=(r*Vp)[okd]/1e6,zp_bri=(rb_*Vpb)[okd]/1e6,
         cap=np.array([sh_[k] for k in ('vp','vs','rho')]),gas=np.array([gas[k] for k in ('vp','vs','rho')]),bri=np.array([bri[k] for k in ('vp','vs','rho')]),
         AB=np.array([[Ag,Bg],[Ab,Bb]]),curv_ang=np.arange(0,41),curv_gas=ar(sh_,gas,np.arange(0,41)),curv_bri=ar(sh_,bri,np.arange(0,41)),
         z=z[sand][okd],vp=Vp[okd],vs=Vs[okd],rho=r[okd]/1000,vpb=Vpb[okd],vsb=Vsb[okd],rhob=rb_[okd]/1000)

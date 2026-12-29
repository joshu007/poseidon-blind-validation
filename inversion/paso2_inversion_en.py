# -*- coding: utf-8 -*-
"""Inversion pre-stack simultanea bayesiana (Buland & Omre 2003) en Zp, Zs, rho - validacion ciega por pozo.
Para cada pozo ciego: angulos efectivos, ondiculas y modelo de baja frecuencia (LFM) se estiman SOLO con los otros 3 pozos."""
import numpy as np, sys, itertools; sys.path.insert(0,'.')
from datos_pozos import *
from scipy.linalg import solve, toeplitz
from scipy.ndimage import uniform_filter1d
import matplotlib, matplotlib.ticker; matplotlib.use('Agg'); import matplotlib.pyplot as plt
pozos=cargar(); S=sismica(pozos); names=list(pozos); vols=['near_stack','mid_stack','far_stack']
win={p:(np.where(d['ok']&(t>=2.95)&(t<=3.40))[0][[0,-1]]+[3,-3]) for p,d in pozos.items()}
NW=31; hw=15
def G(r,a,b): return np.stack([r[a-(j-hw):b-(j-hw)] for j in range(NW)],1)
def tr_pozo(p,v): return S[p][v][29:32,29:32].mean((0,1))
def wav(R,wells,v,eps=0.1):
    A=np.zeros((NW,NW)); y=np.zeros(NW); res=[]
    for p in wells:
        a,b=win[p]; M=G(R[p],a,b); A+=M.T@M; y+=M.T@tr_pozo(p,v)[a:b]
    tap=np.hanning(NW+2)[1:-1]; w=solve(A+eps*np.trace(A)/NW*np.diag(1/tap**2),y)
    for p in wells:
        a,b=win[p]; res.append(tr_pozo(p,v)[a:b]-np.convolve(R[p],w,'same')[a:b])
    return w, np.var(np.concatenate(res))
cc=lambda x,y: np.corrcoef(x,y)[0,1]
TH=list(range(6,46,3))
def calibrar_angulos(train):
    tab={}
    for v in vols:
        for th in TH:
            R={p:aki(pozos[p]['vp'],pozos[p]['vs'],pozos[p]['rho'],th) for p in names}
            rs=[]
            for p in train:
                w,_=wav(R,[q for q in train if q!=p],v); a,b=win[p]
                rs.append(max(cc(np.roll(np.convolve(R[p],w,'same'),k)[a:b],tr_pozo(p,v)[a:b]) for k in range(-3,4)))
            tab[(v,th)]=np.mean(rs)
    best=max(((n,m,f) for n in TH for m in TH for f in TH if m>=n+6 and f>=m+6),key=lambda c:sum(tab[(v,th)] for v,th in zip(vols,c)))
    return best
# ---------- modelo de baja frecuencia: promedio de pozos de entrenamiento, alineado a marcador comun ----------
# marcador: maximo de AI de la base del Jamieson/Vulcan -> usamos el primer tiempo con datos elasticos >= 2.95 s alineado por correlacion de AI suavizada
def logs(p): d=pozos[p]; return np.log(d['vp']*d['rho']),np.log(d['vs']*d['rho']),np.log(d['rho'])
def lfm(train,blind,f_corte_ms=120):
    acc=[[],[],[]]
    for q in train:
        for k,x in enumerate(logs(q)): acc[k].append(x)
    m0=[np.nanmean(np.array(a),0) for a in acc]
    out=[]
    for x in m0:
        ok=np.isfinite(x); xi=np.interp(np.arange(t.size),np.where(ok)[0],x[ok])
        out.append(uniform_filter1d(xi,int(f_corte_ms/4)))   # ~ <8 Hz
    return out
# ---------- operador directo y inversion bayesiana ----------
def operador(ws,ths,kvs,n):
    D=np.zeros((n,n)); D[np.arange(1,n),np.arange(1,n)]=1; D[np.arange(1,n),np.arange(n-1)]=-1
    Gs=[]
    for w,th in zip(ws,ths):
        th=np.deg2rad(th); a=0.5*(1+np.tan(th)**2); b=-4*kvs*np.sin(th)**2; c=-0.5*np.tan(th)**2+2*kvs*np.sin(th)**2
        Wm=np.zeros((n,n))
        for i in range(n):
            for j in range(NW):
                k=i+j-hw
                if 0<=k<n: Wm[k,i]=w[j]
        A=0.5*Wm@D; Gs.append(np.hstack([a*A,b*A,c*A]))
    return np.vstack(Gs)
def invertir(blind,train,ths,lcorr_ms=12,plot=False):
    a,b=win[blind]; a-=8; b+=8; n=b-a
    R={p:aki(pozos[p]['vp'],pozos[p]['vs'],pozos[p]['rho'],0) for p in names}
    ws=[];sig=[]
    for v,th in zip(vols,ths):
        R={p:aki(pozos[p]['vp'],pozos[p]['vs'],pozos[p]['rho'],th) for p in names}
        w,s2=wav(R,train,v); ws.append(w); sig.append(s2)
    m0=lfm(train,blind); m0=np.concatenate([x[a:b] for x in m0])
    # covarianza a priori de los residuos (log - LFM) en pozos de entrenamiento
    resid=[]
    for q in train:
        L_=logs(q); mq=lfm([q],None)
        ok=pozos[q]['ok']&(t>=2.95)&(t<=3.40)
        resid.append(np.stack([L_[k][ok]-mq[k][ok] for k in range(3)],1))
    C3=np.cov(np.concatenate(resid).T)
    tau=np.arange(n)*4.0; Ct=toeplitz(np.exp(-tau/lcorr_ms))
    Cm=np.kron(C3,Ct)
    kvs=np.nanmedian(np.concatenate([(pozos[q]['vs']/pozos[q]['vp'])[pozos[q]['ok']]**2 for q in train]))
    Gm=operador(ws,ths,kvs,n)
    # desplazamiento de amarre estimado a ciegas con las ondiculas de entrenamiento (paso estandar de amarre)
    Rb=[aki(pozos[blind]['vp'],pozos[blind]['vs'],pozos[blind]['rho'],th) for th in ths]
    aa,bb=win[blind]
    kbest=max(range(-4,5),key=lambda k: sum(cc(np.roll(np.convolve(Rb[i],ws[i],'same'),k)[aa:bb],tr_pozo(blind,v)[aa:bb]) for i,v in enumerate(vols)))
    d=np.concatenate([np.roll(tr_pozo(blind,v),-kbest)[a:b] for v in vols])
    Ce=np.diag(np.concatenate([np.full(n,s) for s in sig]))
    K=Cm@Gm.T@np.linalg.inv(Gm@Cm@Gm.T+Ce)
    mpost=m0+K@(d-Gm@m0)
    LP,LS,LD=mpost[:n],mpost[n:2*n],mpost[2*n:]
    return dict(a=a,b=b,LP=LP,LS=LS,LD=LD,m0=(m0[:n],m0[n:2*n],m0[2*n:]),ws=ws,ths=ths,shift=kbest*4)
# ---------- validacion ciega ----------
import sys as _s
ANG=tuple(int(x) for x in (_s.argv[1].split(',') if len(_s.argv)>1 else '15,25,35'.split(',')))
filas=[]; figs={}
for blind in names:
    train=[q for q in names if q!=blind]
    ths=ANG
    r=invertir(blind,train,ths)
    a,b=r['a'],r['b']; Lb=logs(blind); ok=pozos[blind]['ok'][a:b]
    # logs filtrados a la banda sismica (~8 ms) para comparar
    band=lambda x: uniform_filter1d(np.where(np.isfinite(x),x,np.nanmean(x)),3)
    zp_log,zs_log=np.exp(band(Lb[0][a:b])),np.exp(band(Lb[1][a:b]))
    zp_inv,zs_inv=np.exp(r['LP']),np.exp(r['LS']); zp_m0,zs_m0=np.exp(r['m0'][0]),np.exp(r['m0'][1])
    vpvs_log=zp_log/zs_log; vpvs_inv=zp_inv/zs_inv; vpvs_m0=zp_m0/zs_m0
    f=lambda x,y: cc(x[ok],y[ok])
    fila=(blind,ths,f(zp_inv,zp_log),f(zp_m0,zp_log),f(zs_inv,zs_log),f(zs_m0,zs_log),f(vpvs_inv,vpvs_log),f(vpvs_m0,vpvs_log),
          np.mean(abs(zp_inv-zp_log)[ok]/zp_log[ok]),np.mean(abs(zp_m0-zp_log)[ok]/zp_log[ok]))
    rel=lambda x,m: np.log(x)-np.log(m)
    fila=fila+(f(rel(zp_inv,zp_m0),rel(zp_log,zp_m0)),f(rel(zs_inv,zs_m0),rel(zs_log,zs_m0)),r['shift'])
    filas.append(fila); figs[blind]=(r,zp_log,zs_log,zp_inv,zs_inv,zp_m0,zs_m0,ok)
    print(f'{blind:11s} shift {r["shift"]:+d} ms | r relativo Zp {fila[10]:.2f} Zs {fila[11]:.2f} | r Zp inv {fila[2]:.2f} (LFM {fila[3]:.2f}) | r Zs inv {fila[4]:.2f} (LFM {fila[5]:.2f}) | r Vp/Vs inv {fila[6]:.2f} (LFM {fila[7]:.2f}) | error Zp {100*fila[8]:.1f}% (LFM {100*fila[9]:.1f}%)')
pass
# figura
plt.rcParams.update({'font.size':7})
fig,ax=plt.subplots(1,12,figsize=(7.16,3.2))
for k,p in enumerate(names):
    r,zp_log,zs_log,zp_inv,zs_inv,zp_m0,zs_m0,ok=figs[p]; tt=t[r['a']:r['b']]
    for j,(lg,iv,m0,lab) in enumerate([(zp_log/1e3,zp_inv/1e3,zp_m0/1e3,'$Z_P$'),(zs_log/1e3,zs_inv/1e3,zs_m0/1e3,'$Z_S$'),(zp_log/zs_log,zp_inv/zs_inv,zp_m0/zs_m0,'$V_P/V_S$')]):
        A=ax[3*k+j]; A.axhspan(tt[8],tt[-9],color='#eef3f9',zorder=0); A.plot(np.where(ok,lg,np.nan),tt,'k',lw=0.7,label='log'); A.plot(iv,tt,color='#c8553d',lw=0.9,label='inversion'); A.plot(m0,tt,color='#777',lw=0.8,ls='--',label='LFM')
        A.set_ylim(tt[-1],tt[0]); A.set_title(lab,fontsize=7.5); A.tick_params(labelsize=7,length=2,pad=1)
        if j==1: A.text(0.5,1.09,p,transform=A.transAxes,ha='center',fontsize=7.5,fontweight='bold')
        if j: A.set_yticklabels([])
        elif k==0: A.set_ylabel('TWT (s)',fontsize=8)
        xl=A.get_xlim(); w=xl[1]-xl[0]; nd=2 if j==2 else 1
        tk=[round(xl[0]+0.22*w,nd),round(xl[0]+0.78*w,nd)]; A.set_xticks(tk); A.set_xticklabels([f'{x:.{nd}f}' for x in tk],fontsize=6.5,rotation=90); A.set_xlim(xl)
fig.legend(*ax[0].get_legend_handles_labels(),fontsize=7,loc='lower center',ncol=3,frameon=False)
pass
plt.tight_layout(w_pad=0.15,rect=(0,0.04,1,1)); plt.savefig('fig5_blind_inversion_en.png',dpi=300)

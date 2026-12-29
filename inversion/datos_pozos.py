# -*- coding: utf-8 -*-
"""Carga los 4 pozos en tiempo (Vp, Vs, rho) y la sismica near/mid/far en cada pozo. Reutiliza el amarre multipozo."""
import os, sys, glob, numpy as np, lasio, segyio, warnings, openpyxl
from scipy.ndimage import median_filter
warnings.filterwarnings('ignore')
H=os.path.dirname(os.path.abspath(__file__)); P=os.path.dirname(H); W=f'{P}/pozos'
DT=0.004; t=np.arange(1500,5000.1,4)/1000
def L(f): return lasio.read(f,ignore_header_errors=True)
def clean(v,lo,hi): v=np.asarray(v,float).copy(); v[(v<lo)|(v>hi)]=np.nan; return v
def despike(x,w=15,k=3.5):
    y=x.copy(); ok=np.isfinite(x)
    if ok.sum()<w: return y
    m=median_filter(np.where(ok,x,np.nanmedian(x)),w); r=x-m; s=1.4826*np.nanmedian(abs(r[ok])); bad=ok&(abs(r)>k*s); y[bad]=m[bad]; return y
def to_time(twt,vp,vs,rho):
    ok=np.isfinite(twt)&np.isfinite(vp)&np.isfinite(rho); idx=np.round((twt[ok]-t[0])/DT).astype(int); out={}
    for name,arr in [('vp',vp[ok]),('vs',vs[ok]),('rho',rho[ok])]:
        g=np.full(t.size,np.nan)
        for i in np.unique(idx):
            if 0<=i<t.size:
                s=arr[idx==i]; g[i]=np.nanmean(s) if np.isfinite(s).any() else np.nan
        out[name]=g
    return out
def cargar():
    pozos={}
    D=np.load(f'{P}/amarre_poseidon1/amarre_poseidon1.npz')
    pozos['Poseidon-1']=to_time(D['twt'],D['vp'],D['vs'],D['rho'])
    for nom,f,iv,ir in [('Poseidon-2','Poseidon-2/logs/CP_Poseidon2_logs_depth.las',5,8),('Kronos-1','Kronos-1/logs/CP_Kronos1_Logs_depth.las',4,9)]:
        l=L(f'{W}/{f}'); a=l.data; twt=2*clean(a[:,1],0.01,3); vp=304800/despike(clean(a[:,iv],40,200)); rho=despike(clean(a[:,ir],1.8,3.1))
        if nom=='Kronos-1': vs=304800/despike(clean(a[:,6],60,300))
        else:
            s=L(f'{W}/Poseidon-2/logs/CoP Poseidon-2 SonicScanner 6in DT P&S.LAS'); k=[c.mnemonic for c in s.curves if c.mnemonic.upper().startswith('DTSM')][0]
            zt=s.index-21.8; o=np.argsort(zt); vs=np.interp(l.index,zt[o],(304800/despike(clean(s[k],60,300)))[o],left=np.nan,right=np.nan)
        pozos[nom]=to_time(twt,vp,vs,rho)
    ws=openpyxl.load_workbook(f'{W}/Boreas-1/otros/CP_Boreas1_VSP_QC_VSP_TimeDepthListing.xlsx',data_only=True).active
    td=np.array([[r[1],r[5]] for r in ws.iter_rows(values_only=True) if isinstance(r[1],(int,float))]); td=td[np.argsort(td[:,0])]
    s=L(f'{W}/Boreas-1/logs/COP_Boreas-1_S2R2_SSCAN_OH_PnS.las'); z=s.index; o=np.argsort(z); z=z[o]
    vp=304800/despike(clean(s['DTCO'][o],40,200)); vs=304800/despike(clean(s['DTSM'][o],60,300))
    d=L(f'{W}/Boreas-1/logs/COP_WL_Boreas_1_S2R1_HNGS-QCNT-QLDT-CMR_S2R2_MERGE_QAIT_Main.las'); zd=d.index; od=np.argsort(zd)
    rho=np.interp(z,zd[od],despike(clean(d['RHOB_SLDT'][od],1.8,3.1)),left=np.nan,right=np.nan)
    okv=np.isfinite(vp); vpf=np.interp(z,z[okv],vp[okv]); tw=np.r_[0,np.cumsum(2*np.diff(z)/vpf[1:])]
    i0=np.searchsorted(z,td[-1,0]); tw=tw-tw[i0]+td[-1,1]/1000
    twt=np.where(z<=td[-1,0],np.interp(z,td[:,0],td[:,1]/1000),tw)
    pozos['Boreas-1']=to_time(twt,vp,vs,rho)
    # relleno de Vs donde falta: regresion lnVs-lnVp de cada pozo (documentado)
    for p,d_ in pozos.items():
        ok=np.isfinite(d_['vp'])&np.isfinite(d_['vs'])&np.isfinite(d_['rho']); ok2=np.isfinite(d_['vp'])&np.isfinite(d_['rho'])
        a,b=np.polyfit(np.log(d_['vp'][ok]),np.log(d_['vs'][ok]),1)
        fill=ok2&~np.isfinite(d_['vs']); d_['vs_rellenado']=fill.copy(); d_['vs'][fill]=np.exp(b+a*np.log(d_['vp'][fill]))
        d_['ok']=np.isfinite(d_['vp'])&np.isfinite(d_['vs'])&np.isfinite(d_['rho'])
    return pozos
def sismica(pozos,vols=('near_stack','mid_stack','far_stack')):
    S={}
    for p in pozos:
        S[p]={}
        for v in vols:
            with segyio.open(glob.glob(f'{P}/{p}_{v}_il*.sgy')[0]) as s_: S[p][v]=segyio.tools.cube(s_)
    return S
def aki(vp,vs,rho,th):
    """reflectividad Aki-Richards (forma log, Fatti) en cada muestra"""
    th=np.deg2rad(th); k=np.nanmedian((vs/vp)**2)
    LP,LS,LD=np.log(vp*rho),np.log(vs*rho),np.log(rho)
    a=0.5*(1+np.tan(th)**2); b=-4*k*np.sin(th)**2; c=-0.5*np.tan(th)**2+2*k*np.sin(th)**2
    r=np.zeros(vp.size); d=lambda x: np.diff(x)
    r[1:]=0.5*(a*d(LP)+b*d(LS)+c*d(LD))*2/2   # R = 1/2*(a dLP + b dLS + c dLD) con dL ~ 2*contraste relativo
    return np.nan_to_num(r)

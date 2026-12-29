# -*- coding: utf-8 -*-
"""Amarre multipozo Poseidon 3D: Poseidon-1, Poseidon-2, Boreas-1, Kronos-1.
Ondicula comun por volumen (LS conjunto) + validacion ciega leave-one-well-out + control nulo. J. Teruya"""
import os, glob, numpy as np, lasio, segyio, warnings, openpyxl
from scipy.linalg import solve
from scipy.ndimage import median_filter
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
H=os.path.dirname(os.path.abspath(__file__)); P=os.path.dirname(H); W=f'{P}/pozos'
DT=0.004; t=np.arange(1500,5000.1,4)/1000; T0,T1=2.95,3.40
def L(f): return lasio.read(f,ignore_header_errors=True)
def clean(v,lo,hi): v=v.astype(float).copy(); v[(v<lo)|(v>hi)]=np.nan; return v
def despike(x,w=15,k=3.5):
    y=x.copy(); ok=np.isfinite(x)
    if ok.sum()<w: return y
    m=median_filter(np.where(ok,x,np.nanmedian(x)),w); r=x-m; s=1.4826*np.nanmedian(abs(r[ok])); bad=ok&(abs(r)>k*s); y[bad]=m[bad]; return y
def to_time(twt,vp,rho,vs=None):
    ok=np.isfinite(twt)&np.isfinite(vp)&np.isfinite(rho)
    idx=np.round((twt[ok]-t[0])/DT).astype(int); out={}
    for name,arr in [('vp',vp[ok]),('rho',rho[ok])]+([('vs',vs[ok])] if vs is not None else []):
        g=np.full(t.size,np.nan)
        for i in np.unique(idx):
            if 0<=i<t.size: sel=arr[idx==i]; g[i]=np.nanmean(sel) if np.isfinite(sel).any() else np.nan
        out[name]=g
    ai=out['vp']*out['rho']; rc=np.zeros(t.size); r=np.diff(ai)/(ai[1:]+ai[:-1]); rc[1:]=np.nan_to_num(r)
    valid=np.isfinite(ai); valid[1:]&=np.isfinite(ai[:-1]); out['rc']=rc; out['valid']=valid; return out
pozos={}
# --- Poseidon-1 (del amarre individual: T-Z calibrado con checkshots VSP)
D=np.load(f'{P}/amarre_poseidon1/amarre_poseidon1.npz')
pozos['Poseidon-1']=to_time(D['twt'],D['vp'],D['rho'],D['vs'])
# --- Poseidon-2 y Kronos-1: logs del VSP (indice TVD MSL, ADJS = tiempo simple calibrado)
for nom,f,iv,ir in [('Poseidon-2','Poseidon-2/logs/CP_Poseidon2_logs_depth.las',5,8),('Kronos-1','Kronos-1/logs/CP_Kronos1_Logs_depth.las',4,9)]:
    l=L(f'{W}/{f}'); a=l.data
    twt=2*clean(a[:,1],0.01,3); dtc=despike(clean(a[:,iv],40,200)); rho=despike(clean(a[:,ir],1.8,3.1))
    vs=None
    if nom=='Kronos-1': vs=304800/despike(clean(a[:,6],60,300))
    else:   # DTS del Sonic Scanner (MD) -> TVD aprox. MD-21.8 (pozo casi vertical: dMD-dTVD < 1 m en los topes)
        s=L(f'{W}/Poseidon-2/logs/CoP Poseidon-2 SonicScanner 6in DT P&S.LAS'); mn=[c.mnemonic for c in s.curves]
        k=[m for m in mn if m.upper().startswith('DTSM')][0]; zt=s.index-21.8
        vs=np.interp(l.index,np.sort(zt),304800/clean(s[k],60,300)[np.argsort(zt)],left=np.nan,right=np.nan)
    pozos[nom]=to_time(twt,304800/dtc,rho,vs)
# --- Boreas-1: MD; T-Z de la tabla VSP + integracion del sonico dentro del reservorio
ws=openpyxl.load_workbook(f'{W}/Boreas-1/otros/CP_Boreas1_VSP_QC_VSP_TimeDepthListing.xlsx',data_only=True).active
td=np.array([[r[1],r[5]] for r in ws.iter_rows(values_only=True) if isinstance(r[1],(int,float))]); td=td[np.argsort(td[:,0])]
s=L(f'{W}/Boreas-1/logs/COP_Boreas-1_S2R2_SSCAN_OH_PnS.las'); z=s.index; o=np.argsort(z); z=z[o]
dtc=despike(clean(s['DTCO'][o],40,200)); dts=despike(clean(s['DTSM'][o],60,300))
d=L(f'{W}/Boreas-1/logs/COP_WL_Boreas_1_S2R1_HNGS-QCNT-QLDT-CMR_S2R2_MERGE_QAIT_Main.las'); zd=d.index; od=np.argsort(zd)
rho=np.interp(z,zd[od],despike(clean(d['RHOB_SLDT'][od],1.8,3.1)),left=np.nan,right=np.nan)
vp=304800/dtc; okv=np.isfinite(vp); vpf=np.interp(z,z[okv],vp[okv])
tw=np.r_[0,np.cumsum(2*np.diff(z)/vpf[1:])]   # MD~TVD (casi vertical)
i0=np.searchsorted(z,td[-1,0]); tw=tw-tw[i0]+td[-1,1]/1000
twt=np.where(z<=td[-1,0],np.interp(z,td[:,0],td[:,1]/1000),tw)
pozos['Boreas-1']=to_time(twt,vp,rho,304800/dts)
# --- sismica en cada pozo (3x3 trazas centradas)
vols=['near_stack','mid_stack','far_stack','full_stack_agc']; S={}
for p in pozos:
    S[p]={}
    for v in vols:
        with segyio.open(glob.glob(f'{P}/{p}_{v}_il*.sgy')[0]) as s_: c=segyio.tools.cube(s_)
        S[p][v]=(c[29:32,29:32].mean((0,1)),c)
# --- ventana por pozo
win={}
for p,d_ in pozos.items():
    ok=np.where(d_['valid']&(t>=T0)&(t<=T1))[0]; win[p]=(ok[0]+3,ok[-1]-3)
    print(f'{p:11s} ventana {t[win[p][0]]:.3f}-{t[win[p][1]]:.3f} s ({(win[p][1]-win[p][0])*4} ms)')
# --- ondicula LS conjunta
NW=31; hw=NW//2
def G(rc,a,b): return np.stack([rc[a-(j-hw):b-(j-hw)] for j in range(NW)],1)
def wavelet(train,v,shifts,eps=0.1):
    A=np.zeros((NW,NW)); y=np.zeros(NW)
    for p in train:
        a,b=win[p]; M=G(np.roll(pozos[p]['rc'],shifts.get(p,0)),a,b); tr=S[p][v][0][a:b]; tr=tr/np.std(tr)
        A+=M.T@M; y+=M.T@tr
    lam=eps*np.trace(A)/NW; tap=np.hanning(NW+2)[1:-1]
    return solve(A+lam*np.diag(1/tap**2),y)
cc=lambda x,y: np.corrcoef(x,y)[0,1]
def score(p,w,v,trace=None,maxk=3):
    a,b=win[p]; tr=S[p][v][0] if trace is None else trace
    return max((cc(np.roll(np.convolve(pozos[p]['rc'],w,'same'),k)[a:b],tr[a:b]),k*4) for k in range(-maxk,maxk+1))
names=list(pozos); resumen=[]
for v in vols:
    # desplazamiento por pozo estimado con ondicula de todos (1 iteracion)
    w_all=wavelet(names,v,{}); sh={p:score(p,w_all,v)[1]//4 for p in names}
    print(f'\n== {v}: shifts por pozo (ms)',{p:sh[p]*4 for p in names})
    for p in names:
        tr_=[q for q in names if q!=p]; w=wavelet(tr_,v,sh)
        r,k=score(p,w,v)
        c=S[p][v][1]; nul=[score(p,w,v,trace=c[i,j])[0] for i,j in [(0,0),(0,60),(60,0),(60,60),(0,30),(60,30),(30,0),(30,60)]]
        resumen.append((v,p,r,k,np.mean(nul),np.percentile(nul,90),max(nul)))
        print(f'   ciego {p:11s} r={r:.2f} (shift {k:+d} ms) | nulo (trazas a 560-800 m) media {np.mean(nul):.2f} p90 {np.percentile(nul,90):.2f} max {max(nul):.2f}')
np.save(f'{H}/resumen_ciego.npy',np.array(resumen,dtype=object))
# figura: sintetico ciego vs traza para cada pozo (full)
fig,ax=plt.subplots(1,4,figsize=(13,7),sharey=False)
v='full_stack_agc'; w_all=wavelet(names,v,{}); sh={p:score(p,w_all,v)[1]//4 for p in names}
for A,p in zip(ax,names):
    w=wavelet([q for q in names if q!=p],v,sh); a,b=win[p]; r,k=score(p,w,v)
    sy=np.roll(np.convolve(pozos[p]['rc'],w,'same'),k//4); tr3=S[p][v][1][30,24:37]
    sc=np.std(tr3[:,a:b])
    for j,tj in enumerate(tr3): x=tj/sc*0.45+j; A.plot(x,t,'k',lw=.4); A.fill_betweenx(t,j,x,where=x>j,color='k',lw=0)
    for j in [13.6,14.6]: x=sy/np.std(sy[a:b])*0.45+j; A.plot(x,t,color='#1f5fa8',lw=.7); A.fill_betweenx(t,j,x,where=x>j,color='#1f5fa8',lw=0)
    A.set_ylim(t[b]+0.04,t[a]-0.04); A.set_title(f'{p}\nr ciego = {r:.2f}',fontsize=9); A.set_xticks([])
ax[0].set_ylabel('TWT (s)'); fig.suptitle('Amarre multipozo (full stack): sintético con ondícula estimada SIN el pozo (azul) vs. sísmica (negro)',fontsize=10)
plt.tight_layout(rect=[0,0,1,.95]); plt.savefig(f'{H}/fig_amarre_ciego_full.png',dpi=160)

# -*- coding: utf-8 -*-
"""Amarre pozo-sismica Poseidon-1 (Poseidon 3D, Browse Basin). J. Teruya
Datos: LAS de NOPIMS (P00685602), checkshots VSP (P00685603 / Field VSP report), topes WCR Vol.2.
Sismica: subcubos near/mid/far/full (TGS, CC BY 4.0) centrados en IL 3180 / XL 2337."""
import os, glob, numpy as np, lasio, segyio, warnings
from scipy.signal import hilbert
from scipy.ndimage import median_filter
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
H=os.path.dirname(os.path.abspath(__file__)); P=os.path.dirname(H)
L=f'{P}/pozos/Poseidon-1/logs'; OUT=H
DT=0.004; RT=26.4
# ---------- perfiles ----------
def curva(f,mn,lo=-1e9,hi=1e9):
    l=lasio.read(f'{L}/{f}',ignore_header_errors=True); z=l.index; v=l[mn].astype(float)
    v[(v<lo)|(v>hi)]=np.nan; o=np.argsort(z); return z[o],v[o]
z=np.arange(2280,5000,0.1524)
def junta(fuentes):  # prioridad: ultima fuente sobrescribe
    out=np.full(z.size,np.nan)
    for f,mn,lo,hi in fuentes:
        zz,vv=curva(f,mn,lo,hi); ok=np.isfinite(vv)
        vi=np.interp(z,zz[ok],vv[ok],left=np.nan,right=np.nan)
        dentro=(z>=zz[ok].min())&(z<=zz[ok].max()); out[dentro&np.isfinite(vi)]=vi[dentro&np.isfinite(vi)]
    return out
dtc=junta([('Poseidon-1_sonicVISION_processed_run3_2280-3520m_rev.las','DTCO',40,140),
           ('Poseidon-1_sonicVISION_processed_run4_3515-3859m_rev.las','DTCO',40,140),
           ('Poseidon-1_MP3_processing_results_all_runs_3960-4565m_rev.las','DTCO',40,140),
           ('ConocoPhillips_Poseidon-1_Sonic_Scanner_P&S_S2R3.las','DTCO',40,140)])
dts=junta([('Poseidon-1_sonicVISION_processed_run3_2280-3520m_rev.las','DTSM',60,300),
           ('Poseidon-1_sonicVISION_processed_run4_3515-3859m_rev.las','DTSM',60,300),
           ('ConocoPhillips_Poseidon-1_Sonic_Scanner_P&S_S2R3.las','DTSM',60,300)])
rho=junta([('Poseidon-1_Suite1_Run1_FMI-LDS-CNL-GR_ML.las','HROM',1.6,3.1),
           ('Poseidon-1_Suite2_Run1_CMR-LDS-CNL-GR_ML.las','HROM',1.6,3.1)])
gr=junta([('Poseidon-1_Suite1_Run1_GR_downlog_reference.las','GR_EDTC',0,300),
          ('Poseidon-1_Suite2_Run1_CMR-LDS-CNL-GR_ML.las','GR_EDTC',0,300)])
def despike(x,w=15,k=3.5):
    y=x.copy(); ok=np.isfinite(x)
    if ok.sum()<w: return y
    m=median_filter(np.where(ok,x,np.nanmedian(x)),w); r=x-m; s=1.4826*np.nanmedian(abs(r[ok]))
    bad=ok&(abs(r)>k*s); y[bad]=m[bad]; return y
dtc,dts,rho=despike(dtc),despike(dts),despike(rho)
vp=304800/dtc; vs=304800/dts
# hueco de sonico 3859-3959 m: interpolacion lineal (documentado)
okp=np.isfinite(vp); vp_f=np.interp(z,z[okp],vp[okp])
# densidad: Gardner calibrado donde hay HROM
rho[(z>=3845)&(z<3880)]=np.nan                      # washout bajo zapata (HROM ~2.17): descartado
okr=np.isfinite(rho)&okp&(((z>=3880)&(z<3959))|((z>=4545)&(z<4620)))   # Gardner calibrado en lutita Jamieson
b=0.25; a=np.median(rho[okr]/vp[okr]**b); print(f'Gardner calibrado en Jamieson: a={a:.3f}')
rho_f=np.where(np.isfinite(rho),rho,a*vp_f**b)
# ---------- profundidad vertical (MD->TVDSS via topes del WCR) ----------
tops=np.genfromtxt(f'{P}/pozos/Poseidon-1/topes_Poseidon-1.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
md_t=np.r_[0,tops['MD_m']]; tvd_t=np.r_[-RT,tops['TVDSS_m']]
tvd=np.interp(z,md_t,tvd_t)
# ---------- T-Z: checkshots VSP (SRD = MSL) + sonico calibrado ----------
cs=np.genfromtxt(f'{P}/pozos/Poseidon-1/checkshots_VSP_Poseidon-1.csv',delimiter=',',names=True)
cmd=cs['MD_m']; ctwt=cs['TWT_vertical_s']; o=np.argsort(cmd); cmd,ctwt=cmd[o],ctwt[o]
cmd,iu=np.unique(cmd,return_index=True); ctwt=ctwt[iu]
tson=np.r_[0,np.cumsum(2*np.diff(tvd)/vp_f[1:])]
i0=np.argmin(abs(z-cmd[0])) if cmd[0]>z[0] else 0
tson=tson-tson[0]+np.interp(z[0],cmd,ctwt)
drift=np.interp(cmd,z,tson)-ctwt; okd=(cmd>=z[0])&(cmd<=z[-1])
print(f'deriva sonico-checkshot: media {1000*np.mean(drift[okd]):.1f} ms, max {1000*np.max(abs(drift[okd])):.1f} ms')
corr=np.interp(z,cmd[okd],drift[okd])          # constante por debajo del ultimo checkshot
twt=tson-corr
print(f'TWT tope reservorio Plover (4798.4 m): {np.interp(4798.4,z,twt):.3f} s ; fin de perfiles {z[-1]:.0f} m -> {twt[-1]:.3f} s')
# ---------- reflectividad en tiempo ----------
t=np.arange(1500,5000.1,4)/1000
ai=vp_f*rho_f
idx=np.round((twt-t[0])/DT).astype(int); aig=np.full(t.size,np.nan)
for i in np.unique(idx):
    if 0<=i<t.size: aig[i]=np.mean(ai[idx==i])
rc=np.zeros(t.size); rr=np.diff(aig)/(aig[1:]+aig[:-1]); rc[1:]=np.nan_to_num(rr)
okt=np.where(np.isfinite(aig))[0]; a0,b0=okt[0]+5,okt[-1]-5
# ---------- sismica ----------
def traza(vol):
    f=glob.glob(f'{P}/Poseidon-1_{vol}_il*.sgy')[0]
    with segyio.open(f) as s: c=segyio.tools.cube(s); ts=s.samples/1000
    assert np.allclose(ts,t); return c[29:32,29:32].mean((0,1)), c
def ricker(f,Lw=0.2):
    tt=np.arange(-Lw/2,Lw/2+1e-9,DT); a_=(np.pi*f*tt)**2; return tt,(1-2*a_)*np.exp(-a_)
def rot(w,ph): return np.real(hilbert(w)*np.exp(-1j*np.deg2rad(ph)))
def cc(x,y): return np.corrcoef(x,y)[0,1]
res={}
for vol in ['full_stack_agc','near_stack','mid_stack','far_stack']:
    tr,cube=traza(vol); best=(-9,)
    for f in range(10,41,2):
        _,w=ricker(f)
        for ph in range(-180,180,15):
            sy=np.convolve(rc,rot(w,ph),'same')
            for sh in range(-25,26):
                c=cc(np.roll(sy,sh)[a0:b0],tr[a0:b0])
                if c>best[0]: best=(c,f,ph,sh*4)
    res[vol]=(best,tr,cube); print(f'{vol:15s} r={best[0]:.2f}  Ricker {best[1]} Hz  fase {best[2]} deg  shift {best[3]:+d} ms  (ventana {t[a0]:.2f}-{t[b0]:.2f} s)')
ar,br=np.searchsorted(t,np.interp(4560,z,twt)),np.searchsorted(t,np.interp(4970,z,twt))
print(f'--- ventana reservorio {t[ar]:.3f}-{t[br]:.3f} s ({(br-ar)*4} ms) ---')
res_r={}
for vol in ['full_stack_agc','near_stack','mid_stack','far_stack']:
    tr=res[vol][1]; best=(-9,)
    for f in range(14,41,2):
        _,w=ricker(f)
        for ph in range(-180,180,15):
            sy=np.convolve(rc,rot(w,ph),'same')
            for sh in range(-15,16):
                c=cc(np.roll(sy,sh)[ar:br],tr[ar:br])
                if c>best[0]: best=(c,f,ph,sh*4)
    res_r[vol]=best; print(f'{vol:15s} r={best[0]:.2f}  Ricker {best[1]} Hz  fase {best[2]}  shift {best[3]:+d} ms')
# con los parametros globales del full, cuanto da en el reservorio
bfg=res['full_stack_agc'][0]; _,wg=ricker(bfg[1]); syg=np.roll(np.convolve(rc,rot(wg,bfg[2]),'same'),bfg[3]//4)
print('reservorio con parametros globales (full): r=%.2f'%cc(syg[ar:br],res['full_stack_agc'][1][ar:br]))
# ventanas locales con los parametros del full stack
bf=res['full_stack_agc'][0]; _,w=ricker(bf[1]); w=rot(w,bf[2]); syn=np.roll(np.convolve(rc,w,'same'),bf[3]//4)
loc=[(t[i+25],cc(syn[i:i+50],res['full_stack_agc'][1][i:i+50])) for i in range(a0,b0-50,10)]
# lateral
lat=np.array([[cc(syn[a0:b0],res['full_stack_agc'][2][i,j,a0:b0]) for j in range(0,61,5)] for i in range(0,61,5)])
print('r lateral (cada 5 trazas, centro=pozo): max %.2f en offset IL %+d XL %+d; en pozo %.2f'%(lat.max(),(np.unravel_index(lat.argmax(),lat.shape)[0]-6)*5,(np.unravel_index(lat.argmax(),lat.shape)[1]-6)*5,lat[6,6]))
np.savez(f'{OUT}/amarre_poseidon1.npz',z=z,tvd=tvd,twt=twt,vp=vp,vs=vs,rho=rho,rho_f=rho_f,gr=gr,t=t,rc=rc,syn=syn)
# ---------- figura ----------
plt.rcParams.update({'font.size':7})
fig,ax=plt.subplots(1,7,figsize=(7.16,5.0),sharey=True,gridspec_kw={'width_ratios':[1,1,1,1,1.8,1.8,1]})
T=twt+bf[3]/1000
ax[0].plot(gr,T,'k',lw=.5); ax[0].set_xlabel('GR (API)')
ax[1].plot(vp/1000,T,'k',lw=.5); ax[1].plot(vs/1000,T,color='#1f5fa8',lw=.5); ax[1].set_xlabel(r'$V_P$, $V_S$ (km s$^{-1}$)')
ax[2].plot(rho_f,T,color='#999',lw=.5); ax[2].plot(rho,T,'k',lw=.6); ax[2].set_xlabel('ρ (g cm$^{-3}$)')
ax[3].plot(vp_f*rho_f/1000,T,'k',lw=.5); ax[3].set_xlabel('$Z_P$ (km s$^{-1}$ g cm$^{-3}$)',fontsize=6)
for k,vol in enumerate(['full_stack_agc','near_stack']):
    A=ax[4+k]; tr3=res[vol][2][30,25:36]; s=np.std(tr3[:,a0:b0])
    for j,tj in enumerate(tr3): x=tj/s*0.4+j; A.plot(x,t,'k',lw=.4); A.fill_betweenx(t,j,x,where=x>j,color='k',lw=0)
    sy=syn/np.std(syn[a0:b0])*0.4
    for j in [12.5,13.5]: x=sy+j; A.plot(x,t,color='#1f5fa8',lw=.6); A.fill_betweenx(t,j,x,where=x>j,color='#1f5fa8',lw=0)
    A.set_title(f'{vol.split("_")[0]}  r={res[vol][0][0]:.2f}'); A.set_xticks([])
lt=np.array(loc); ax[6].plot(lt[:,1],lt[:,0],'k-o',ms=2,lw=1); ax[6].set_xlim(-0.5,1); ax[6].axvline(0.6,ls='--',color='#bbb'); ax[6].set_xlabel('Local r (200 ms)')
for _,r_ in enumerate(tops):
    if r_['MD_m']>z[0]:
        tt_=np.interp(r_['MD_m'],z,T)
        for A in ax: A.axhline(tt_,color='#c8553d',lw=.6)
        ax[0].text(ax[0].get_xlim()[0] if False else 0,tt_,' '+(lambda n: 'Plover volc.' if 'volc' in n else ('Plover res.' if 'reserv' in n else n.split()[0].split('-')[0]))(str(r_['formacion'])),color='#c8553d',fontsize=6,va='bottom',clip_on=True,bbox=dict(fc='w',ec='none',pad=0.3,alpha=0.8))
ax[0].set_ylim(T[-1]+0.05,1.85); ax[0].set_ylabel('TWT (s)')
fig.suptitle(f'Poseidon-1: Ricker {bf[1]} Hz, phase {bf[2]}°, shift {bf[3]:+d} ms, r = {bf[0]:.2f} ({t[a0]:.2f}–{t[b0]:.2f} s)',fontsize=7.5)
plt.tight_layout(rect=[0,0,1,.97]); plt.savefig(f'{OUT}/fig3_tie_poseidon1_en.png',dpi=300)

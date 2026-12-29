# -*- coding: utf-8 -*-
"""AVO Poseidon - paso 4: figura resumen del flujo AVO (6 etapas)."""
import os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
H=os.path.dirname(os.path.abspath(__file__)); P=os.path.dirname(H)
exec(open(f'{H}/avo_comun.py').read())
F=np.load(f'{H}/fisica_rocas_P1.npz'); Sy=np.load(f'{H}/sintetico_P1.npz'); At=np.load(f'{H}/atributos.npz'); V=np.load(f'{H}/validacion_AB.npy',allow_pickle=True)
Dp=np.load(f'{P}/amarre_poseidon1/amarre_poseidon1.npz')
RED,BLU,GRN,GRY='#c8553d','#1f5fa8','#3a8f4b','#888'
plt.rcParams.update({'font.size':8.5,'axes.titlesize':9,'axes.labelsize':8.5})
fig=plt.figure(figsize=(24,14.5))
fig.text(0.015,0.965,'AVO WORKFLOW — Poseidon 3D, Browse Basin',fontsize=22,fontweight='bold')
fig.text(0.015,0.94,'Near / mid / far stacks (nominal 15°/25°/35°), four wells, Plover reservoir (top reservoir to +80 ms)',fontsize=11,color='#444')
fig.text(0.55,0.955,'Goal: use amplitude variation with angle to test whether the Plover gas sands\nhave a seismic fluid signature that can be mapped away from the wells.',fontsize=11,
         bbox=dict(boxstyle='round',fc='#fff3c4',ec='#d9b84a'))
cols=['1  Data preparation and QC','2  Well calibration and rock physics','3  AVO analysis (intercept, gradient)','4  AVO attributes','5  Interpretation and integration','6  Decision and next steps']
ccol=['#f6d5d0','#d8ead2','#d3e2f3','#e3d7f0','#fbe3c6','#d6eef0']
L0,W0,G0=0.02,0.148,0.013
for k,(c,cl) in enumerate(zip(cols,ccol)):
    x=L0+k*(W0+G0); fig.patches.append(FancyBboxPatch((x,0.885),W0,0.035,boxstyle='round,pad=0.003',fc=cl,ec='#999',transform=fig.transFigure))
    fig.text(x+W0/2,0.902,c,ha='center',va='center',fontsize=10.5,fontweight='bold')
    if k<5: fig.text(x+W0+G0/2,0.902,'→',ha='center',va='center',fontsize=16)
def ax_(k,y,h,w=None,dx=0): return fig.add_axes([L0+k*(W0+G0)+0.02+dx,y,(w or W0-0.03),h])
# --- 1 QC: trazas por stack en Poseidon-1 y correlacion de amarre por pozo
p='Poseidon-1'; a,b=win[p]; tt=t[a:b]
ax=ax_(0,0.50,0.35)
for k,(v,c) in enumerate(zip(vols,[BLU,GRN,RED])):
    x=-tr(p,v)[a:b]/g[v]; ax.plot(k+x*2.2,tt,c,lw=1); ax.fill_betweenx(tt,k,k+x*2.2,where=x>0,color=c,alpha=.5,lw=0)
ax.axhline(3.152,color='k',ls='--',lw=.8); ax.text(2.45,3.150,'top reservoir',fontsize=7.5,ha='right',va='top')
ax.set_xticks([0,1,2]); ax.set_xticklabels(['near\n15°','mid\n25°','far\n35°']); ax.set_ylim(tt[-1],tt[0]); ax.set_ylabel('TWT (s)')
ax.set_title('Poseidon-1 angle stacks (scaled, +A = impedance increase)')
ax=ax_(0,0.235,0.20)
rr=np.array([[cc(np.roll(np.convolve(R[q]['th'][th],wn,'same'),sh[q])[win[q][0]:win[q][1]],tr(q,v)[win[q][0]:win[q][1]]) for v,th in zip(vols,TH)] for q in names])
xx=np.arange(4)
for k,(v,c) in enumerate(zip(['near','mid','far'],[BLU,GRN,RED])): ax.bar(xx+(k-1)*0.27,rr[:,k],0.27,color=c,label=v)
ax.set_xticks(xx); ax.set_xticklabels([n.replace('Poseidon','P') for n in names]); ax.set_ylim(0,1); ax.set_ylabel('tie r'); ax.legend(fontsize=7,ncol=3,loc='upper center')
ax.set_title('Synthetic–seismic correlation per stack')
fig.text(L0+0.004,0.195,'• Amplitude-preserved stacks; angle ranges not\n  published (nominal 15°/25°/35° used)\n• Per-stack gain from wells: %.3g / %.3g / %.3g\n• Common near-stack wavelet; tie shifts %s ms\n• Far stack at Poseidon-2 ties poorly (r = %.2f):\n  far-stack phase differs'%(g['near_stack'],g['mid_stack'],g['far_stack'],'/'.join(str(4*sh[q]) for q in names),rr[1,2]),fontsize=8.5,va='top')
# --- 2 Pozos y fisica de rocas
z=Dp['z']; m=(z>4550)&(z<5080)
ax=ax_(1,0.50,0.35,w=0.11)
ax.plot(Dp['vp'][m]/1000,z[m],BLU,lw=.6,label='$V_P$'); ax.plot(Dp['vs'][m]/1000,z[m],GRN,lw=.6,label='$V_S$'); ax.plot(Dp['rho'][m]*1.5,z[m],RED,lw=.6,label='ρ ×1.5')
ax.plot(F['vpb']/1000,F['z'],'.',color='#6fa8dc',ms=2,label='$V_P$ brine (Gassmann)')
ax.axhspan(4798.4,5079,color='#ffe9a8',alpha=.5,lw=0); ax.text(1.6,4810,'Plover reservoir',fontsize=7.5,va='top')
ax.set_ylim(5080,4550); ax.set_xlabel('km s$^{-1}$ (ρ: g cm$^{-3}$ ×1.5)'); ax.set_ylabel('MD (m)'); ax.legend(fontsize=6.5,loc='lower left'); ax.set_title('Poseidon-1 logs')
ax=ax_(1,0.235,0.20)
ax.scatter(F['phi']*100,F['vpvs_bri'],s=6,c=BLU,alpha=.6,label='brine (Gassmann)'); ax.scatter(F['phi']*100,F['vpvs_gas'],s=6,c=RED,alpha=.6,label='gas (in situ)')
ax.set_xlabel('Density porosity (%)'); ax.set_ylabel('$V_P/V_S$'); ax.legend(fontsize=7); ax.set_title('Net Plover sand, Poseidon-1')
gs,bs=F['gas'],F['bri']
fig.text(L0+(W0+G0)+0.004,0.195,'• Net sand: GR ≤ 75 API, φ ≥ 6%% (22 m);\n  median φ = %.1f%% (WCR: 10.7%%)\n• Gassmann, $S_w$ = 0.365 → brine:\n  $V_P$ %.0f → %.0f m/s, ρ %.2f → %.2f g/cm³\n  $V_P/V_S$ %.2f → %.2f'%(np.median(F['phi'])*100,gs[0],bs[0],gs[2],bs[2],gs[0]/gs[1],bs[0]/bs[1]),fontsize=8.5,va='top')
# --- 3 AVO: interfaz y escala sismica
ang=F['curv_ang']; cl=lambda A_,B_: 'I' if A_>0.02 else ('II' if A_>-0.02 else ('III' if B_<0 else 'IV'))
ax=ax_(2,0.50,0.35)
ax.plot(ang,F['curv_gas'],RED,lw=2,label='gas sand (class %s)'%cl(*F['AB'][0])); ax.plot(ang,F['curv_bri'],BLU,lw=2,label='brine sand (class %s)'%cl(*F['AB'][1]))
ax.axhline(0,color='k',lw=.6); ax.set_xlabel('Angle (°)'); ax.set_ylabel('R(θ)'); ax.legend(fontsize=7.5); ax.set_title('Interface: 30 m above top vs net sand')
ax.text(1,-0.17,'R(θ) ≈ A + B sin²θ\ngas: A=%.3f, B=%.3f\nbrine: A=%.3f, B=%.3f'%(*F['AB'][0],*F['AB'][1]),fontsize=8)
ax=ax_(2,0.235,0.20)
ax.plot(Sy['ang'],Sy['cg'],RED,lw=2,label='synthetic, gas (in situ)'); ax.plot(Sy['ang'],Sy['cb'],BLU,lw=2,ls='--',label='synthetic, brine')
ax.plot(TH,At['ampP1'],'ko',ms=6,label='seismic (3 stacks)'); A1,B1=At['abP1']; ax.plot(Sy['ang'],A1+B1*np.sin(np.deg2rad(Sy['ang']))**2,'k:',lw=1)
ax.set_xlabel('Angle (°)'); ax.set_ylabel('Amplitude'); ax.legend(fontsize=6.8,loc='lower right'); ax.set_title('Seismic scale, Poseidon-1 top reservoir')
fig.text(L0+2*(W0+G0)+0.004,0.195,'• Interface: gas → class III, brine → class II\n• Seismic scale: A = %.2f, B = %+.2f (dims\n  with angle); synthetic matches seismic\n• Fluid change at top: ΔA = %+.3f, ΔB = %+.3f\n  → event dominated by lithology'%(A1,B1,Sy['abg'][0]-Sy['abb'][0],Sy['abg'][1]-Sy['abb'][1]),fontsize=8.5,va='top')
# --- 4 mapas
il0,xl0=int(At['il0']),int(At['xl0']); wells={'Poseidon-1':(800,167),'Poseidon-2':(476,114),'Boreas-1':(612,33),'Kronos-1':(30,500)}
for k,(M,lab) in enumerate([(At['mA'],'Intercept A'),(At['mB'],'Gradient B'),(At['mP'],'A×B where A<0 (class III indicator)')]):
    ax=ax_(3,0.675-k*0.228,0.175); v=np.percentile(abs(M),98)
    im=ax.imshow(M.T,origin='lower',aspect='auto',cmap='RdBu_r' if k<2 else 'PuOr_r',vmin=-v,vmax=v,extent=[il0,il0+M.shape[0],xl0,xl0+M.shape[1]])
    for q,(i,j) in wells.items(): ax.plot(il0+i,xl0+j,'*',color='yellow',ms=12,mec='k',mew=.8)
    ax.set_title(lab,fontsize=8.5); ax.tick_params(labelsize=6.5); plt.colorbar(im,ax=ax,fraction=0.05,pad=0.02).ax.tick_params(labelsize=6)
fig.text(L0+3*(W0+G0)+0.004,0.195,'• Mean over Plover interval (80 ms)\n• Stars: wells (seed points of the horizon)\n• Wells rank %s percentile in A×B\n• Boreas-1 ranks highest, but its horizon\n  is 95 ms off: interval misplaced there'%('/'.join(f"{np.mean(At['mP']<=At['mP'][i,j])*100:.0f}" for i,j in wells.values())),fontsize=8.5,va='top')
# --- 5 crossplot y seccion
ax=ax_(4,0.50,0.35)
hb=ax.hexbin(At['XA'],At['XB'],gridsize=70,bins='log',cmap='Greys',extent=(-0.5,0.5,-1.2,1.2),mincnt=1)
xa=np.linspace(-0.5,0.5,10); m_,c_=At['trend']; ax.plot(xa,m_*xa+c_,color=GRN,lw=1.5,label='background trend B = %.1fA'%m_)
ax.plot(*At['abP1'],'o',color=RED,ms=8,mec='k',label='P1 top reservoir (seismic)'); ax.plot(*Sy['abg'],'s',color=RED,ms=6,mec='k',label='P1 synthetic, gas'); ax.plot(*Sy['abb'],'s',color=BLU,ms=6,mec='k',label='P1 synthetic, brine')
ax.axhline(0,color='k',lw=.5); ax.axvline(0,color='k',lw=.5); ax.set_xlim(-0.5,0.5); ax.set_ylim(-1.2,1.2); ax.set_xlabel('Intercept A'); ax.set_ylabel('Gradient B'); ax.legend(fontsize=6.8,loc='upper right')
ax.set_title('Intercept vs gradient, Plover interval')
ax=ax_(4,0.235,0.20)
sec=At['secA']*At['secB']*(At['secA']<0); tA=At['tA']; v=np.percentile(abs(sec),99)
ax.imshow(sec.T,aspect='auto',cmap='PuOr_r',vmin=-v,vmax=v,extent=[0,sec.shape[0],tA[-1],tA[0]])
ax.plot(np.arange(sec.shape[0]),At['topsec'],'k--',lw=.7)
for kx,q in zip(At['pos'],At['ruta']): ax.axvline(kx,color=RED,lw=.8); ax.text(kx+3,tA[0]+0.02,str(q).replace('Poseidon','P'),color=RED,fontsize=7,backgroundcolor='w')
ax.set_ylabel('TWT (s)'); ax.set_xlabel('trace along line'); ax.set_title('A×B (A<0) through the wells')
fig.text(L0+4*(W0+G0)+0.004,0.195,'• Strong A–B anticorrelation (r = %.2f):\n  background trend dominates\n• P1 (A<0, B>0) plots below the trend\n• Gas and brine synthetics overlap\n• Dashed: top Plover reservoir'%np.corrcoef(At['XA'],At['XB'])[0,1],fontsize=8.5,va='top')
# --- 6 decision
x6=L0+5*(W0+G0)
txt='Blind check of seismic A and B at the wells\n(wavelet and gains from the other 3 wells;\nnull p90 from traces 560–800 m away)\n\n'+'\n'.join(f"{str(r_[0]):11s} A {r_[2]:.2f} ({r_[3]:.2f})  B {r_[4]:.2f} ({r_[5]:.2f})" for r_ in V)
fig.text(x6+0.004,0.86,txt,fontsize=8.3,va='top',family='monospace',bbox=dict(fc='white',ec='#bbb'))
dec=['Validated: A ties blind at P1, P2, Kronos;\nB only at P1 and Kronos',
     'Gas effect at seismic scale is ~2% of\nthe top-reservoir amplitude: AVO cannot\nseparate gas from brine here',
     'Do not high-grade prospects on A×B;\nuse it for lithology and structure',
     'Get stack angle ranges (processing\nreport) and gathers; rerun',
     'Next: fault-guided LFM, more wells,\nrock-physics-constrained inversion']
for k,d_ in enumerate(dec): fig.text(x6+0.004,0.66-k*0.09,'✔ '+d_ if k<1 else '• '+d_,fontsize=9,va='top')
# --- cajas inferiores
boxes=[(0.02,'#fde2e0','WHY use AVO here?',['Angle-dependent amplitude adds $V_S$ and density\ninformation to the impedance-only stack','Test of the gas signature predicted by rock physics','Independent check of the simultaneous inversion']),
       (0.35,'#dfeaf7','WHEN is AVO appropriate? (Poseidon status)',['✔ Four wells with $V_P$, $V_S$, ρ tied blind','✔ Rock-physics model (Gassmann, $S_w$ = 0.365)','✘ Stack angle ranges unknown; no gathers','✘ Thin (22 m), tight (φ ≈ 9%) sands at 4.8 km: weak fluid contrast']),
       (0.68,'#fff1c9','Key takeaway',['AVO anomaly ≠ hydrocarbons: at Poseidon-1 the synthetic gas and\nbrine responses differ by only ΔA = %+.3f at the top reservoir'%(Sy['abg'][0]-Sy['abb'][0]),'The A×B map is not tied to the gas wells; blind B fails at Poseidon-2','The value comes from integration: logs + rock physics + seismic'])]
for x,cl_,tt_,items in boxes:
    fig.patches.append(FancyBboxPatch((x,0.005),0.30,0.072,boxstyle='round,pad=0.004',fc=cl_,ec='#999',transform=fig.transFigure))
    fig.text(x+0.006,0.07,tt_,fontsize=10.5,fontweight='bold',va='top')
    fig.text(x+0.006,0.052,'\n'.join(('' if i.startswith(('✔','✘')) else '• ')+i for i in items),fontsize=8,va='top')
plt.savefig(f'{H}/AVO_workflow_Poseidon.png',dpi=170); print('ok')

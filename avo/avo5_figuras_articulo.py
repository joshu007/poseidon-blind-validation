# -*- coding: utf-8 -*-
"""Figuras AVO para el articulo (ingles, 300 dpi): fig9 fisica de rocas/curvas AVO, fig10 atributos y crossplot."""
import os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H=os.path.dirname(os.path.abspath(__file__))
F=np.load(f'{H}/fisica_rocas_P1.npz'); Sy=np.load(f'{H}/sintetico_P1.npz'); At=np.load(f'{H}/atributos.npz')
RED,BLU,GRN='#c8553d','#1f5fa8','#3a8f4b'; TH=[15,25,35]
plt.rcParams.update({'font.size':7.5})
cl=lambda A_,B_: 'I' if A_>0.02 else ('II' if A_>-0.02 else ('III' if B_<0 else 'IV'))
fig,ax=plt.subplots(1,3,figsize=(7.16,2.25))
mk=F['phi']<=0.2; ax[0].scatter(F['phi'][mk]*100,F['vpvs_bri'][mk],s=8,c=BLU,alpha=.6,label='brine (Gassmann)'); ax[0].scatter(F['phi'][mk]*100,F['vpvs_gas'][mk],s=8,c=RED,alpha=.6,label='gas (in situ)')
ax[0].set_xlabel('Density porosity (%)'); ax[0].set_ylabel('$V_P/V_S$'); ax[0].legend(fontsize=6,loc='lower right',framealpha=0.9); ax[0].set_title('(a) Net sand, Poseidon-1',fontsize=7.5)
ang=F['curv_ang']
ax[1].plot(ang,F['curv_gas'],RED,lw=2,label='gas sand (class %s)'%cl(*F['AB'][0])); ax[1].plot(ang,F['curv_bri'],BLU,lw=2,label='brine sand (class %s)'%cl(*F['AB'][1]))
ax[1].axhline(0,color='k',lw=.6); ax[1].set_xlabel('Incidence angle (°)'); ax[1].set_ylabel('$R(\\theta)$'); ax[1].legend(fontsize=6.5); ax[1].set_title('(b) Interface response',fontsize=7.5)
ax[2].plot(Sy['ang'],Sy['cg'],RED,lw=2,label='synthetic, gas (in situ)'); ax[2].plot(Sy['ang'],Sy['cb'],BLU,lw=2,ls='--',label='synthetic, brine (Gassmann)')
ax[2].plot(TH,At['ampP1'],'ko',ms=6,label='seismic, near/mid/far'); A1,B1=At['abP1']; ax[2].plot(Sy['ang'],A1+B1*np.sin(np.deg2rad(Sy['ang']))**2,'k:',lw=1,label='seismic fit $A+B\\sin^2\\theta$')
ax[2].set_xlabel('Incidence angle (°)'); ax[2].set_ylabel('Scaled amplitude'); ax[2].set_ylim(-0.27,0.06); ax[2].legend(fontsize=6,loc='upper left',frameon=False); ax[2].set_title('(c) Seismic scale',fontsize=7.5)
plt.tight_layout(); plt.savefig(f'{H}/fig9_avo_rockphysics_en.png',dpi=300)
il0,xl0=int(At['il0']),int(At['xl0']); wells={'Poseidon-1':(800,167),'Poseidon-2':(476,114),'Boreas-1':(612,33),'Kronos-1':(30,500)}
plt.rcParams.update({'font.size':7})
fig,ax=plt.subplots(2,2,figsize=(7.16,5.4))
for A_,(M,lab,cm) in zip(ax.flat[:3],[(At['mA'],'(a) Mean intercept $A$','RdBu_r'),(At['mB'],'(b) Mean gradient $B$','RdBu_r'),(At['mP'],'(c) Mean $A\\times B$ where $A<0$','PuOr_r')]):
    v=np.percentile(abs(M),98); im=A_.imshow(M.T,origin='lower',aspect='auto',cmap=cm,vmin=-v,vmax=v,extent=[il0,il0+M.shape[0],xl0,xl0+M.shape[1]])
    for q,(i,j) in wells.items(): A_.plot(il0+i,xl0+j,'*',color='yellow',ms=7,mec='k',mew=.5,zorder=5); A_.annotate(q,(il0+i,xl0+j),xytext={'Poseidon-1':(-50,12),'Poseidon-2':(-48,8),'Boreas-1':(-44,8),'Kronos-1':(7,-9)}[q],textcoords='offset points',fontsize=6,bbox=dict(fc='w',ec='none',pad=0.8,alpha=0.85),zorder=4,arrowprops=dict(arrowstyle='-',lw=0.5,color='k',shrinkA=0,shrinkB=3))
    plt.colorbar(im,ax=A_,fraction=0.046,pad=0.02); A_.set_title(lab); A_.set_xlabel('Inline'); A_.set_ylabel('Crossline')
A_=ax[1,1]; A_.hexbin(At['XA'],At['XB'],gridsize=70,bins='log',cmap='Greys',extent=(-0.5,0.5,-1.2,1.2),mincnt=1)
xa=np.linspace(-0.5,0.5,10); m_,c_=At['trend']; A_.plot(xa,m_*xa+c_,color=GRN,lw=1.5,label='background trend, $B=%.1fA$'%m_)
A_.plot(*At['abP1'],'o',color=RED,ms=8,mec='k',label='Poseidon-1 top reservoir, seismic'); A_.plot(*Sy['abg'],'s',color=RED,ms=7,mec='k',label='Poseidon-1 synthetic, gas'); A_.plot(*Sy['abb'],'s',color=BLU,ms=7,mec='k',label='Poseidon-1 synthetic, brine')
A_.axhline(0,color='k',lw=.5); A_.axvline(0,color='k',lw=.5); A_.set_xlim(-0.5,0.5); A_.set_ylim(-1.2,1.2); A_.set_xlabel('Intercept $A$'); A_.set_ylabel('Gradient $B$'); A_.legend(fontsize=6,loc='upper right'); A_.set_title('(d) Intercept–gradient crossplot, Plover interval')
plt.tight_layout(); plt.savefig(f'{H}/fig10_avo_attributes_en.png',dpi=300); print('ok')

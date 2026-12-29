# -*- coding: utf-8 -*-
"""Figura de la prueba Monte Carlo del protocolo (version ampliada, ronda 3)."""
import os, glob, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import beta
R=os.path.dirname(os.path.abspath(__file__))
D={e:np.load(f'{R}/r10_{e}.npy') for e in 'ABCDEF'}
for e in ['B0','B2','G','HB']: D[e]=np.load(f'{R}/r10x_{e}_1.npy')
D['H']=np.concatenate([np.load(f) for f in sorted(glob.glob(f'{R}/r10x_H_[12].npy'))])
rej=lambda X,col: np.nanmean(X[:,col]<=0.05)
def ci(X,col):
    k=int(np.nansum(X[:,col]<=0.05)); n=int(np.sum(np.isfinite(X[:,col])))
    return (beta.ppf(0.025,k,n-k+1) if k>0 else 0.), (beta.ppf(0.975,k+1,n-k) if k<n else 1.)
rows=[('B\nno info','B',False),('B0\nno info,\nno shift\nsearch','B0',False),('B2\nno info,\nshared\nsmooth part','B2',False),('HB\nno info,\nrealistic','HB',False),
      ('A\nnoise =\nsignal','A',False),('G\nper-stack\nnoise','G',False),('H\nrealistic','H',False),('H\ndiagonal\nprior','H',True),
      ('C\nno $Z_S$\ninfo','C',False),('C\ndiagonal\nprior','C',True),('D\nshort\nwindow','D',False),('F\ntrue angles\n5/20/45°','F',False),('E\nlow noise\n(0.3)','E',False)]
plt.rcParams.update({'font.size':7.5})
fig,ax=plt.subplots(1,2,figsize=(7.16,3.1),gridspec_kw=dict(width_ratios=[2.1,1]))
lab1=[r[0].replace('\n',' ') for r in rows]
y=np.arange(len(rows))[::-1].astype(float); y[:4]+=0.6
cols=['#1f5fa8','#3a8f4b','#c8553d']; labs=['relative $Z_P$','relative $Z_S$','relative $V_P/V_S$']; h=0.26
for k in range(3):
    v=np.array([rej(D[e],(15 if dg else 5)+k) for _,e,dg in rows]); ax[0].barh(y+(1-k)*h,v,h,color=cols[k],label=labs[k])
    if k==0:
        lh=np.array([ci(D[e],(15 if dg else 5)) for _,e,dg in rows]); ax[0].errorbar(v,y+h,xerr=[v-lh[:,0],lh[:,1]-v],fmt='none',ecolor='k',lw=0.6,capsize=1.5)
ax[0].axvline(0.05,color='k',ls='--',lw=0.8)
ax[0].set_yticks(y); ax[0].set_yticklabels(lab1,fontsize=7); ax[0].set_xlim(0,1); ax[0].set_xlabel('fraction of blind tests with $p\\leq0.05$')
ax[0].axhline((y[3]+y[4])/2,color='0.6',lw=0.6)
ax[0].legend(fontsize=6.5,loc='upper right',bbox_to_anchor=(1.0,1.0),frameon=False,title='top block: no information',title_fontsize=6.5); ax[0].set_title('(a) False-positive rate and power (400 tests each)',fontsize=8)
for k,(e,lab) in enumerate([('A','informative'),('B','no information')]):
    X=D[e]; bp=ax[1].boxplot([X[:,3],X[:,4],X[:,0]],positions=np.array([0,1.4,2.8])+k*0.38-0.19,widths=0.32,patch_artist=True,showfliers=False,medianprops=dict(color='k'))
    for b_ in bp['boxes']: b_.set_facecolor(['#9cc3e6','#f2b8a8'][k])
ax[1].set_xticks([0,1.4,2.8]); ax[1].set_xticklabels(['abs. $Z_P$\ninversion','abs. $Z_P$\nLFM only','relative\n$Z_P$'],fontsize=6.5)
ax[1].plot([],[],'s',color='#9cc3e6',label='informative'); ax[1].plot([],[],'s',color='#f2b8a8',label='no information'); ax[1].legend(fontsize=7,loc='lower left',frameon=False)
ax[1].set_ylabel('correlation with the true log'); ax[1].set_title('(b) Absolute vs relative',fontsize=8)
plt.tight_layout(); plt.savefig(f'{R}/fig_protocol_synthetic_en.png',dpi=300)
for name,e,dg in rows:
    X=D[e]; o=15 if dg else 5; m=10 if dg else 0
    print(name.replace('\n',' '),e,'|',[round(rej(X,o+k),3) for k in range(3)],'| rel',[round(np.nanmean(X[:,m+k]),2) for k in range(3)],'| abs %.2f LFM %.2f'%(np.nanmean(X[:,3]),np.nanmean(X[:,4])),'| CI',np.round(ci(X,o),3))

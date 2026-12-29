# -*- coding: utf-8 -*-
"""Figura de la prueba sintetica del protocolo: tasas de rechazo por escenario y correlaciones absolutas vs relativas."""
import os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=os.path.dirname(os.path.abspath(__file__)); D={e:np.load(f'{R}/r10_{e}.npy') for e in 'ABCDEF'}
rej=lambda X,col: np.nanmean(X[:,col]<=0.05)
rows=[('Informative\n(noise =\nsignal)','A',False),('No information\n(type I error)','B',False),('No AVO info\n(correlated\nprior)','C',False),
      ('No AVO info\n(diagonal\nprior)','C',True),('Short window\n(184 ms)','D',False),('True angles\n5/20/45°','F',False),('Low noise\n(0.3)','E',False)]
plt.rcParams.update({'font.size':8.5}); fig,ax=plt.subplots(1,2,figsize=(12,4.2),gridspec_kw=dict(width_ratios=[2.3,1]))
x=np.arange(len(rows)); cols=['#1f5fa8','#3a8f4b','#c8553d']; labs=['relative $Z_P$','relative $Z_S$','relative $V_P/V_S$']
for k in range(3):
    v=[rej(D[e],(15 if dg else 5)+k) for _,e,dg in rows]; ax[0].bar(x+(k-1)*0.26,v,0.26,color=cols[k],label=labs[k])
ax[0].axhline(0.05,color='k',ls='--',lw=1); ax[0].text(len(rows)-0.55,0.075,'nominal 0.05',ha='right',fontsize=7.5)
ax[0].set_xticks(x); ax[0].set_xticklabels([r[0] for r in rows],fontsize=7.3); ax[0].set_ylabel('fraction of blind tests with $p\\leq0.05$'); ax[0].set_ylim(0,1.13); ax[0].legend(fontsize=7.5,loc='upper center',ncol=3,frameon=False)
ax[0].set_title('(a) Power and false-positive rate (400 blind tests per case)')
for k,(e,lab) in enumerate([('A','informative'),('B','no information')]):
    X=D[e]; bp=ax[1].boxplot([X[:,3],X[:,4],X[:,0]],positions=np.array([0,1,2])+k*0.38-0.19,widths=0.32,patch_artist=True,showfliers=False)
    for b in bp['boxes']: b.set_facecolor(['#9cc3e6','#f2b8a8'][k])
ax[1].set_xticks([0,1,2]); ax[1].set_xticklabels(['absolute $Z_P$\n(inversion)','absolute $Z_P$\n(LFM only)','relative $Z_P$'],fontsize=7.5)
ax[1].plot([],[],'s',color='#9cc3e6',label='informative'); ax[1].plot([],[],'s',color='#f2b8a8',label='no information'); ax[1].legend(fontsize=7.5,loc='lower left')
ax[1].set_ylabel('correlation with the true log'); ax[1].set_title('(b) Absolute vs relative scores')
plt.tight_layout(); plt.savefig(f'{R}/fig_protocol_synthetic_en.png',dpi=300)
for name,e,dg in rows:
    X=D[e]; o=15 if dg else 5; m=10 if dg else 0
    print(name.replace('\n',' '),'| rechazo',[round(rej(X,o+k),2) for k in range(3)],'| medias rel',[round(np.nanmean(X[:,m+k]),2) for k in range(3)],'| abs inv %.2f LFM %.2f'%(np.nanmean(X[:,3]),np.nanmean(X[:,4])))

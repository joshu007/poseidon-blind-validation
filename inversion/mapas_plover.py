import numpy as np, segyio, glob, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
# tope del reservorio Plover en TWT (s) en cada pozo (informes WCR/VSP)
P1=np.load('../amarre_poseidon1/amarre_poseidon1.npz'); top={'Poseidon-1':float(np.interp(4798.4,P1['z'],P1['twt'])),
     'Poseidon-2':3.214,'Kronos-1':3.130,'Boreas-1':3.1537}
ref={'Poseidon-2':'Plover B Shale (VSP)','Kronos-1':'Marker 2 (VSP)','Boreas-1':'Top Plover (WCR)','Poseidon-1':'Top reservorio (WCR)'}
fig,ax=plt.subplots(2,4,figsize=(16,8)); out=[]
for k,p in enumerate(['Poseidon-1','Poseidon-2','Kronos-1','Boreas-1']):
    R=dict(np.load(f'volumenes/{p}_resultado.npz')); tt=R['t']; lag=R['lag']
    ni,nj,_=R['Zp'].shape; zp=np.zeros((ni,nj)); vv=np.zeros((ni,nj))
    for i in range(ni):
        for j in range(nj):
            a=np.searchsorted(tt,top[p]+lag[i,j]*0.004); b=a+20
            zp[i,j]=R['Zp'][i,j,a:b].mean(); vv[i,j]=R['VpVs'][i,j,a:b].mean()
    im=ax[0,k].imshow(zp.T,origin='lower',cmap='viridis'); ax[0,k].plot(30,30,'w*',ms=12,mec='k'); ax[0,k].set_title(f'{p}\nZp medio, tope Plover +80 ms',fontsize=9); plt.colorbar(im,ax=ax[0,k],fraction=.046)
    im=ax[1,k].imshow(vv.T,origin='lower',cmap='RdYlBu',vmin=1.55,vmax=1.85); ax[1,k].plot(30,30,'w*',ms=12,mec='k'); ax[1,k].set_title('Vp/Vs medio',fontsize=9); plt.colorbar(im,ax=ax[1,k],fraction=.046)
    for A in ax[:,k]: A.set_xlabel('inline (rel.)',fontsize=8); A.set_ylabel('crossline (rel.)',fontsize=8)
    out.append(f'{p}: tope {top[p]:.3f} s ({ref[p]}) | Zp {zp.min():.0f}-{zp.max():.0f} | Vp/Vs {vv.min():.2f}-{vv.max():.2f} (pozo {vv[30,30]:.2f})')
fig.suptitle('Inversión simultánea – atributos del intervalo Plover (subcubos de ~1.1 × 0.75 km centrados en cada pozo)',fontsize=10)
plt.tight_layout(rect=[0,0,1,.95]); plt.savefig('volumenes/mapas_plover.png',dpi=130)
print('\n'.join(out))
for f in sorted(glob.glob("volumenes/*.sgy")):
    with segyio.open(f) as s: c=segyio.tools.cube(s); print(f'{f:40s} {c.shape} t {s.samples[0]:.0f}-{s.samples[-1]:.0f} ms  rango {np.nanmin(c):.3g}-{np.nanmax(c):.3g}')

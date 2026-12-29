import numpy as np, glob, segyio, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P='..'; names=['Poseidon-1','Poseidon-2','Kronos-1','Boreas-1']
fig,ax=plt.subplots(4,4,figsize=(15,15))
for k,p in enumerate(names):
    R=np.load(f'volumenes/{p}_resultado.npz'); tt=R['t']; sh=int(R['shift'])
    with segyio.open(glob.glob(f'{P}/{p}_full_stack_agc_il*.sgy')[0]) as s: c=segyio.tools.cube(s); ts=s.samples/1000
    ia=np.searchsorted(ts,tt[0]); sec=np.roll(c,-sh//4,axis=2)[30,:,ia:ia+tt.size]
    im=ax[k,0].imshow(R['lag'].T*4,origin='lower',cmap='RdBu_r',vmin=-100,vmax=100); ax[k,0].plot(30,30,'k*',ms=10); ax[k,0].set_title(f'{p}: desfase estructural (ms)',fontsize=9); plt.colorbar(im,ax=ax[k,0],fraction=.046)
    pc=np.percentile(abs(sec),98); ax[k,1].imshow(sec.T,aspect='auto',cmap='gray_r',vmin=-pc,vmax=pc,extent=[0,60,tt[-1],tt[0]]); ax[k,1].plot(30+0*tt,tt,'r',lw=.6)
    ax[k,1].plot(np.arange(61),tt[0]+0.12+R['lag'][30]*0.004,'c',lw=1); ax[k,1].set_title('full stack (inline del pozo) + desfase',fontsize=9)
    im=ax[k,2].imshow(R['Zp'][30].T,aspect='auto',cmap='viridis',extent=[0,60,tt[-1],tt[0]]); ax[k,2].set_title('Zp invertido',fontsize=9); plt.colorbar(im,ax=ax[k,2],fraction=.046)
    im=ax[k,3].imshow(R['VpVs'][30].T,aspect='auto',cmap='RdYlBu',vmin=1.55,vmax=1.95,extent=[0,60,tt[-1],tt[0]]); ax[k,3].set_title('Vp/Vs invertido',fontsize=9); plt.colorbar(im,ax=ax[k,3],fraction=.046)
plt.tight_layout(); plt.savefig('volumenes/qc_volumenes.png',dpi=110)

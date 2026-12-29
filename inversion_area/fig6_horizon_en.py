import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
h=np.load('horizonte_final.npy'); il0,xl0=2380,2170
wells={'Poseidon-1':(3180,2337,48),'Poseidon-2':(2856,2284,5),'Kronos-1':(2410,2670,13),'Boreas-1':(2992,2203,95)}
plt.rcParams.update({'font.size':7})
fig,ax=plt.subplots(figsize=(3.5,2.8))
im=ax.imshow(1000*h.T,origin='lower',aspect='auto',cmap='viridis_r',extent=[il0,il0+h.shape[0]-1,xl0,xl0+h.shape[1]-1])
plt.colorbar(im,ax=ax,label='Horizon time, Montara top + 40.5 ms (ms TWT)')
for p,(i,j,e) in wells.items():
    ax.plot(i,j,'k*',ms=7,mec='w'); ax.annotate(f'{p}\nblind error +{e} ms',(i,j),xytext={'Poseidon-1':(-80,12),'Boreas-1':(-62,4),'Poseidon-2':(-60,6),'Kronos-1':(6,-14)}[p],textcoords='offset points',backgroundcolor='w',fontsize=6)
ax.set_xlabel('Inline'); ax.set_ylabel('Crossline')
plt.tight_layout(); plt.savefig('fig6_horizon_en.png',dpi=300); print('ok')

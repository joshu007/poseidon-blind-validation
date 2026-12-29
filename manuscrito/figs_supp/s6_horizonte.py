# Fig. S6 a ancho de pagina, aspecto real del area (bins 18.75 x 12.5 m) y barra de color del alto del mapa
import os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.abspath(os.path.join(HERE,'..','..'))
IA=os.path.join(ROOT,'inversion_area')
h=np.load(f'{IA}/horizonte_final.npy'); il0,xl0=2380,2170
wells={'Poseidon-1':(3180,2337,48),'Poseidon-2':(2856,2284,5),'Kronos-1':(2410,2670,13),'Boreas-1':(2992,2203,95)}
off={'Poseidon-1':(-118,10),'Boreas-1':(-112,2),'Poseidon-2':(-108,6),'Kronos-1':(8,-14)}
plt.rcParams.update({'font.size':7})
fig,ax=plt.subplots(figsize=(7.16,3.1))
im=ax.imshow(1000*h.T,origin='lower',aspect=12.5/18.75,cmap='viridis_r',extent=[il0,il0+h.shape[0]-1,xl0,xl0+h.shape[1]-1])
for p,(i,j,e) in wells.items():
    ax.plot(i,j,'k*',ms=8,mec='w'); ax.annotate(f'{p}, blind error +{e} ms',(i,j),xytext=off[p],textcoords='offset points',fontsize=6.5,bbox=dict(fc='w',ec='none',pad=1))
ax.set_xlabel('Inline'); ax.set_ylabel('Crossline')
plt.subplots_adjust(left=0.08,right=0.86,bottom=0.13,top=0.97); fig.canvas.draw(); p=ax.get_position()
cax=fig.add_axes([p.x1+0.015,p.y0,0.015,p.height]); plt.colorbar(im,cax=cax,label='Horizon time (ms TWT)')
plt.savefig('fig6_horizon_en.png',dpi=300,bbox_inches='tight',pad_inches=0.02); print('ok')

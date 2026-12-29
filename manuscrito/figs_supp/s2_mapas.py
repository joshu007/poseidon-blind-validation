# Fig. S2 rehecha: mismos mapas que a7_figuras_en.py (Zp y Vp/Vs medios, tope Plover = horizonte+55 ms, 80 ms), lado a lado, barras de color del alto del mapa
import os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.ndimage import median_filter, uniform_filter
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.abspath(os.path.join(HERE,'..','..'))
IA=os.path.join(ROOT,'inversion_area'); OUT=HERE
cache=f'{OUT}/s2_mapas.npz'
tw=np.load(f'{IA}/t_inv.npy'); il0,xl0=np.load(f'{IA}/ilxl.npy')
H=uniform_filter(median_filter(np.load(f'{IA}/horizonte_final.npy'),11),41,mode='nearest'); ni,nj=H.shape
if not os.path.exists(cache):
    Zp=np.load(f'{IA}/Zp_area.npy',mmap_mode='r'); Zs=np.load(f'{IA}/Zs_area.npy',mmap_mode='r')
    zpm=np.zeros((ni,nj)); vvm=np.zeros((ni,nj))
    for i in range(ni):
        zi=np.asarray(Zp[i]); si=np.asarray(Zs[i])
        a=np.clip(np.searchsorted(tw,H[i]+0.055),0,len(tw)-20); idx=a[:,None]+np.arange(20)[None,:]
        zz=np.take_along_axis(zi,idx,1); ss=np.take_along_axis(si,idx,1); zpm[i]=zz.mean(1); vvm[i]=(zz/ss).mean(1)
    np.savez(cache,zpm=zpm,vvm=vvm)
D=np.load(cache); zpm,vvm=D['zpm'],D['vvm']
wells={'Poseidon-1':(800,167),'Poseidon-2':(476,114),'Boreas-1':(612,33),'Kronos-1':(30,500)}
off={'Poseidon-1':(-44,7),'Boreas-1':(6,4),'Poseidon-2':(-42,6),'Kronos-1':(6,-9)}
ext=[il0,il0+ni-1,xl0,xl0+nj-1]; asp=12.5/18.75
plt.rcParams.update({'font.size':7})
fig,ax=plt.subplots(1,2,figsize=(7.16,2.05))
for A,M,cm,lab,vl,tt in [(ax[0],zpm/1000.,'viridis',r'$Z_P$ (km s$^{-1}$ g cm$^{-3}$)',(None,None),r'(a) Mean $Z_P$, Plover interval'),
                          (ax[1],vvm,'RdYlBu',r'$V_P/V_S$',(1.6,1.85),r'(b) Mean $V_P/V_S$, same interval')]:
    im=A.imshow(M.T,origin='lower',cmap=cm,extent=ext,aspect=asp,vmin=vl[0],vmax=vl[1])
    for p,(i,j) in wells.items():
        A.plot(il0+i,xl0+j,'k*',ms=7,mec='w'); A.annotate(p,(il0+i,xl0+j),fontsize=6,xytext=off[p],textcoords='offset points',bbox=dict(fc='w',ec='none',pad=0.5))
    A.set_xlabel('Inline'); A.set_ylabel('Crossline'); A.set_title(tt,fontsize=7); A.set_xticks([2400,2600,2800,3000,3200]); A._im=im; A._lab=lab
plt.subplots_adjust(left=0.065,right=0.895,bottom=0.2,top=0.88,wspace=0.72); fig.canvas.draw()
for A in ax:
    p=A.get_position(); cax=fig.add_axes([p.x1+0.012,p.y0,0.012,p.height]); plt.colorbar(A._im,cax=cax,label=A._lab)
plt.savefig(f'{OUT}/fig7_maps_plover_en.png',dpi=300,bbox_inches='tight',pad_inches=0.02)
print('ok', zpm.min(),zpm.max())

import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
tw=np.load('t_inv.npy'); il0,xl0=np.load('ilxl.npy')
Zp=np.load('Zp_area.npy',mmap_mode='r'); Zs=np.load('Zs_area.npy',mmap_mode='r')
from scipy.ndimage import uniform_filter
H=uniform_filter(median_filter(np.load('horizonte_final.npy'),11),41,mode='nearest'); ni,nj=H.shape
wells={'Poseidon-1':(800,167),'Poseidon-2':(476,114),'Boreas-1':(612,33),'Kronos-1':(30,500)}
# ventana del reservorio: tope reservorio Plover = horizonte + 55 ms (definido en Poseidon-1), 80 ms de espesor
zpm=np.zeros((ni,nj)); vvm=np.zeros((ni,nj))
for i in range(ni):
    zi=np.asarray(Zp[i]); si=np.asarray(Zs[i])
    a=np.clip(np.searchsorted(tw,H[i]+0.055),0,len(tw)-20)
    idx=a[:,None]+np.arange(20)[None,:]
    zz=np.take_along_axis(zi,idx,1); ss=np.take_along_axis(si,idx,1)
    zpm[i]=zz.mean(1); vvm[i]=(zz/ss).mean(1)
pass
ext=[il0,il0+ni-1,xl0,xl0+nj-1]; asp=12.5/18.75
plt.rcParams.update({'font.size':7})
fig,ax=plt.subplots(2,1,figsize=(3.5,4.2))
for A,M,cm,lab,vl in [(ax[0],zpm/1000.,'viridis',r'Mean $Z_P$ (km s$^{-1}$ g cm$^{-3}$)',None),(ax[1],vvm,'RdYlBu',r'Mean $V_P/V_S$',(1.6,1.85))]:
    im=A.imshow(M.T,origin='lower',cmap=cm,extent=ext,aspect=asp,vmin=None if vl is None else vl[0],vmax=None if vl is None else vl[1])
    for p,(i,j) in wells.items(): A.plot(il0+i,xl0+j,'k*',ms=7,mec='w'); A.annotate(p,(il0+i,xl0+j),fontsize=6,xytext={'Poseidon-1':(-42,6),'Boreas-1':(5,4),'Poseidon-2':(-40,5),'Kronos-1':(6,-8)}[p],textcoords='offset points',color='k',bbox=dict(fc='w',ec='none',pad=0.5))
    plt.colorbar(im,ax=A,label=lab); A.set_xlabel('inline'); A.set_ylabel('crossline')
ax[0].set_title(r'(a) Mean $Z_P$, Plover interval',fontsize=7)
ax[1].set_title(r'(b) Mean $V_P/V_S$, same interval',fontsize=7)
plt.tight_layout(); plt.savefig('fig7_maps_plover_en.png',dpi=300)
# seccion arbitraria Kronos-1 -> Poseidon-2 -> Boreas-1 -> Poseidon-1
ruta=['Kronos-1','Poseidon-2','Boreas-1','Poseidon-1']; pts=[]
for a,b in zip(ruta[:-1],ruta[1:]):
    (i0,j0),(i1,j1)=wells[a],wells[b]; L=int(max(abs(i1-i0),abs(j1-j0)))
    pts+= [(int(round(i0+(i1-i0)*s/L)),int(round(j0+(j1-j0)*s/L))) for s in range(L)]
pts.append(wells[ruta[-1]])
sz=np.array([np.asarray(Zp[i,j]) for i,j in pts]); sv=np.array([np.asarray(Zp[i,j])/np.asarray(Zs[i,j]) for i,j in pts])
full=np.load('full_stack_agc.npy',mmap_mode='r'); tA=np.load('t.npy'); a0=np.searchsorted(tA,tw[0]-1e-6)
ss=np.array([np.asarray(full[i,j,a0:a0+len(tw)]) for i,j in pts])
pos=[0]; [pos.append(pos[-1]+int(max(abs(wells[b][0]-wells[a][0]),abs(wells[b][1]-wells[a][1])))) for a,b in zip(ruta[:-1],ruta[1:])]
plt.rcParams.update({'font.size':7})
fig,ax=plt.subplots(3,1,figsize=(3.5,4.6),sharex=True)
pc=np.percentile(abs(ss),98); im0=ax[0].imshow(ss.T,aspect='auto',cmap='gray_r',vmin=-pc,vmax=pc,extent=[0,len(pts),tw[-1],tw[0]]); cb=plt.colorbar(im0,ax=ax[0],label='Amplitude (×10$^4$)',pad=0.02,fraction=0.05); cb.set_ticks([-1e4,0,1e4]); cb.set_ticklabels(['−1','0','1']); ax[0].set_title('(a) Full stack')
im=ax[1].imshow(sz.T/1000.,aspect='auto',cmap='viridis',extent=[0,len(pts),tw[-1],tw[0]]); plt.colorbar(im,ax=ax[1],label=r'$Z_P$ (km s$^{-1}$ g cm$^{-3}$)',pad=0.02,fraction=0.05); ax[1].set_title(r'(b) Inverted $Z_P$')
im=ax[2].imshow(sv.T,aspect='auto',cmap='RdYlBu',vmin=1.55,vmax=1.95,extent=[0,len(pts),tw[-1],tw[0]]); plt.colorbar(im,ax=ax[2],label=r'$V_P/V_S$',pad=0.02,fraction=0.05); ax[2].set_title(r'(c) Inverted $V_P/V_S$')
hp=[H[i,j] for i,j in pts]
for A in ax:
    for k,p in zip(pos,ruta):
        A.axvline(k,color='r',lw=.8)
        if A is ax[0]:
            pl={'Kronos-1':(4,'left','bottom'),'Poseidon-2':(-4,'right','top'),'Boreas-1':(4,'left','top'),'Poseidon-1':(-4,'right','bottom')}[p]
            A.text(k+pl[0],(tw[0]+0.012) if pl[2]=='top' else (tw[-1]-0.012),p,color='r',fontsize=6.5,ha=pl[1],va=pl[2],bbox=dict(fc='w',ec='none',pad=0.5))
    A.plot(np.arange(len(pts)),np.array(hp)+0.055,'w--',lw=.8); A.set_ylabel('TWT (s)')
ax[2].set_xlabel('Trace along the line')
plt.tight_layout(); plt.savefig('fig8_section_wells_en.png',dpi=300)
print('Zp mapa %.0f-%.0f ; VpVs mapa %.2f-%.2f (p5-p95 %.2f-%.2f)'%(zpm.min(),zpm.max(),vvm.min(),vvm.max(),*np.percentile(vvm,[5,95])))

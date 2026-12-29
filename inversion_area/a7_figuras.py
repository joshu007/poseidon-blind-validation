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
np.save('mapa_Zp_plover.npy',zpm); np.save('mapa_VpVs_plover.npy',vvm)
ext=[il0,il0+ni-1,xl0,xl0+nj-1]; asp=12.5/18.75
fig,ax=plt.subplots(2,1,figsize=(12,10))
for A,M,cm,lab,vl in [(ax[0],zpm,'viridis','Zp medio (m/s·g/cc)',None),(ax[1],vvm,'RdYlBu','Vp/Vs medio',(1.6,1.85))]:
    im=A.imshow(M.T,origin='lower',cmap=cm,extent=ext,aspect=asp,vmin=None if vl is None else vl[0],vmax=None if vl is None else vl[1])
    for p,(i,j) in wells.items(): A.plot(il0+i,xl0+j,'k*',ms=13,mec='w'); A.annotate(p,(il0+i,xl0+j),fontsize=8,xytext=(5,5),textcoords='offset points',color='k',backgroundcolor='w')
    plt.colorbar(im,ax=A,label=lab); A.set_xlabel('inline'); A.set_ylabel('crossline')
ax[0].set_title('Inversión simultánea – Zp medio, intervalo Plover (tope reservorio + 80 ms)')
ax[1].set_title('Vp/Vs medio, mismo intervalo')
plt.tight_layout(); plt.savefig('mapas_area_plover.png',dpi=130)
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
fig,ax=plt.subplots(3,1,figsize=(14,11),sharex=True)
pc=np.percentile(abs(ss),98); im0=ax[0].imshow(ss.T,aspect='auto',cmap='gray_r',vmin=-pc,vmax=pc,extent=[0,len(pts),tw[-1],tw[0]]); plt.colorbar(im0,ax=ax[0],label='amplitud'); ax[0].set_title('Full stack – línea arbitraria entre pozos')
im=ax[1].imshow(sz.T,aspect='auto',cmap='viridis',extent=[0,len(pts),tw[-1],tw[0]]); plt.colorbar(im,ax=ax[1],label='Zp'); ax[1].set_title('Zp invertido')
im=ax[2].imshow(sv.T,aspect='auto',cmap='RdYlBu',vmin=1.55,vmax=1.95,extent=[0,len(pts),tw[-1],tw[0]]); plt.colorbar(im,ax=ax[2],label='Vp/Vs'); ax[2].set_title('Vp/Vs invertido')
hp=[H[i,j] for i,j in pts]
for A in ax:
    for k,p in zip(pos,ruta): A.axvline(k,color='r',lw=.8); A.text(k,tw[0]+0.01,p,color='r',fontsize=8)
    A.plot(np.arange(len(pts)),np.array(hp)+0.055,'w--',lw=.8); A.set_ylabel('TWT (s)')
ax[2].set_xlabel('trazas a lo largo de la línea (línea blanca: tope reservorio Plover estimado)')
plt.tight_layout(); plt.savefig('seccion_entre_pozos.png',dpi=120)
print('Zp mapa %.0f-%.0f ; VpVs mapa %.2f-%.2f (p5-p95 %.2f-%.2f)'%(zpm.min(),zpm.max(),vvm.min(),vvm.max(),*np.percentile(vvm,[5,95])))

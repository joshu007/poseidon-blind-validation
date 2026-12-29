import numpy as np, segyio, glob, time, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
tw=np.load('t_inv.npy'); n=tw.size; il0,xl0=np.load('ilxl.npy')
Zp=np.load('Zp_area.npy',mmap_mode='r'); Zs=np.load('Zs_area.npy',mmap_mode='r'); Rh=np.load('rho_area.npy',mmap_mode='r')
ni,nj,_=Zp.shape
# --- SEG-Y (cabeceras copiadas del near_stack del area)
import shutil, os
ref0=glob.glob('../AREA_near_stack_il*.sgy')[0]; ref=os.path.expanduser('~/ref_near.sgy')
if not os.path.exists(ref): shutil.copy(ref0,ref)
for nom in ['Zp','Zs','rho','VpVs']:
    import os, shutil; os.makedirs(os.path.expanduser('~/tmp_segy'),exist_ok=True)
    out=os.path.expanduser(f'~/tmp_segy/AREA_{nom}_il{il0}-{il0+ni-1}_xl{xl0}-{xl0+nj-1}.sgy'); t0=time.time()
    with segyio.open(ref) as src:
        spec=segyio.tools.metadata(src); spec.samples=tw*1000; spec.format=5
        with segyio.create(out,spec) as dst:
            dst.text[0]=src.text[0]; dst.bin=src.bin; dst.bin.update(hns=n,format=5,hdt=4000)
            for k in range(src.tracecount):
                h=src.header[k]; dst.header[k]={segyio.su.iline:h[segyio.su.iline],segyio.su.xline:h[segyio.su.xline],segyio.su.cdpx:h[segyio.su.cdpx],
                    segyio.su.cdpy:h[segyio.su.cdpy],segyio.su.scalco:h[segyio.su.scalco],segyio.su.ns:n,segyio.su.dt:4000,segyio.su.delrt:int(round(tw[0]*1000))}
            for i in range(ni):
                blk=(np.asarray(Zp[i])/np.asarray(Zs[i])) if nom=='VpVs' else np.asarray({'Zp':Zp,'Zs':Zs,'rho':Rh}[nom][i])
                for j in range(nj): dst.trace[i*nj+j]=np.ascontiguousarray(blk[j],dtype=np.float32)
    shutil.copy(out,os.path.basename(out)); os.remove(out); print(os.path.basename(out),f'{time.time()-t0:.0f} s',flush=True)

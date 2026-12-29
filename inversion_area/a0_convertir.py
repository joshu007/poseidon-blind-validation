import segyio, numpy as np, glob, time, os
T0,T1=2.880,3.480
for v in ['near_stack','mid_stack','far_stack','full_stack_agc']:
    out=f'{v}.npy'
    if os.path.exists(out): print('ya',out); continue
    f=glob.glob(f'../AREA_{v}_il*.sgy')[0]; t0=time.time()
    with segyio.open(f) as s:
        ts=s.samples/1000; a=np.searchsorted(ts,T0-1e-6); b=np.searchsorted(ts,T1+1e-6)
        ni,nj=len(s.ilines),len(s.xlines)
        mm=np.lib.format.open_memmap(out,mode="w+",dtype=np.float32,shape=(int(ni),int(nj),int(b-a)))
        for k,il in enumerate(s.ilines): mm[k]=s.iline[il][:,a:b]
        mm.flush(); np.save('t.npy',ts[a:b]); np.save('ilxl.npy',np.array([s.ilines[0],s.xlines[0]]))
    print(v,mm.shape,f'{time.time()-t0:.0f}s')

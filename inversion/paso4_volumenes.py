# -*- coding: utf-8 -*-
"""Inversion simultanea bayesiana de los subcubos near/mid/far (Poseidon-1, Poseidon-2, Boreas-1, Kronos-1).
Modo produccion: ondiculas, a priori y desplazamientos con los 4 pozos. LFM del pozo del cubo, desplazado traza a traza
segun el buzamiento medido por correlacion con la traza del pozo. Salida: SEG-Y de Zp, Zs, rho, Vp/Vs + figuras."""
import numpy as np, sys, os, glob, segyio, time
sys.argv=['x','15,25,35']
exec(open('paso2_inversion.py').read().split('# ---------- validacion ciega ----------')[0])
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.linalg import toeplitz
ANG=(15,25,35); T_A,T_B=2.90,3.45
ia,ib=np.searchsorted(t,T_A),np.searchsorted(t,T_B); n=ib-ia
OUT='volumenes'; os.makedirs(OUT,exist_ok=True)
# ondiculas y ruido con los 4 pozos
ws=[];sig=[]
for v,th in zip(vols,ANG):
    R={p:aki(pozos[p]['vp'],pozos[p]['vs'],pozos[p]['rho'],th) for p in names}
    w,s2=wav(R,names,v); ws.append(w); sig.append(s2)
kvs=np.nanmedian(np.concatenate([(pozos[q]['vs']/pozos[q]['vp'])[pozos[q]['ok']]**2 for q in names]))
Gm=operador(ws,ANG,kvs,n)
# a priori (residuos log - LFM de los 4 pozos)
resid=[]
for q in names:
    L_=logs(q); mq=lfm([q],None); ok=pozos[q]['ok']&(t>=2.95)&(t<=3.40)
    resid.append(np.stack([L_[k][ok]-mq[k][ok] for k in range(3)],1))
C3=np.cov(np.concatenate(resid).T); Ct=toeplitz(np.exp(-np.arange(n)*4.0/12)); Cm=np.kron(C3,Ct)
Ce=np.diag(np.concatenate([np.full(n,s) for s in sig]))
K=Cm@Gm.T@np.linalg.inv(Gm@Cm@Gm.T+Ce)       # mismo operador para todas las trazas
print('ondiculas/a priori listos; correlacion a priori lnZp-lnZs-lnRho:\n',np.round(C3/np.sqrt(np.outer(np.diag(C3),np.diag(C3))),2))
def escribir(path,cubo,ref):
    with segyio.open(ref) as src:
        spec=segyio.tools.metadata(src); spec.samples=(t[ia:ib]*1000); spec.format=5
        with segyio.create(path,spec) as dst:
            dst.text[0]=src.text[0]; dst.bin=src.bin; dst.bin.update(hns=n,format=5)
            for i in range(src.tracecount):
                h=dict(src.header[i]); h[segyio.su.ns]=n; h[segyio.su.delrt]=int(round(T_A*1000)); dst.header[i]=h
            dst.trace=np.ascontiguousarray(cubo.reshape(-1,n),dtype=np.float32)
resumen={}
for p in names:
    t0=time.time()
    # desplazamiento de amarre del pozo (con las 4 ondiculas)
    Rb=[aki(pozos[p]['vp'],pozos[p]['vs'],pozos[p]['rho'],th) for th in ANG]; aa,bb=win[p]
    kt=max(range(-4,5),key=lambda k: sum(cc(np.roll(np.convolve(Rb[i],ws[i],'same'),k)[aa:bb],tr_pozo(p,v)[aa:bb]) for i,v in enumerate(vols)))
    cubes=[np.roll(S[p][v],-kt,axis=2) for v in vols]
    ni,nj,_=cubes[0].shape
    # buzamiento: desfase de cada traza respecto a la traza del pozo (full-band near+far), ventana del objetivo
    ref=sum(c[29:32,29:32].mean((0,1))[ia:ib] for c in cubes)
    # seguimiento desde el pozo hacia afuera (crecimiento de region): cada traza busca +-3 muestras alrededor
    # del desfase de su vecino ya resuelto -> evita saltos de ciclo y permite buzamientos grandes
    import heapq
    full=sum(c for c in cubes)
    pad=40; seg=lambda i,j,k: full[i,j,ia-pad+k:ib+pad+k] if False else np.roll(full[i,j],-k)[ia+12:ib-12]
    lag=np.full((ni,nj),np.nan); score=np.zeros((ni,nj)); lag[30,30]=0
    heap=[(0.0,30,30)]; done=np.zeros((ni,nj),bool)
    while heap:
        _,i,j=heapq.heappop(heap)
        if done[i,j]: continue
        done[i,j]=True
        for di,dj in ((1,0),(-1,0),(0,1),(0,-1)):
            a_,b_=i+di,j+dj
            if 0<=a_<ni and 0<=b_<nj and not done[a_,b_]:
                k0=int(lag[i,j]); nb=full[29:32,29:32].mean((0,1))[ia+12:ib-12]
                cand=[(np.corrcoef(np.roll(full[a_,b_],-k)[ia+12:ib-12],nb)[0,1],k) for k in range(k0-3,k0+4)]
                cbest,kb=max(cand)
                if np.isnan(lag[a_,b_]) or cbest>score[a_,b_]:
                    lag[a_,b_]=kb; score[a_,b_]=cbest; heapq.heappush(heap,(-cbest,a_,b_))
    lag=np.clip(lag,-30,30)
    lag=median_filter(lag,5)
    # LFM del pozo del cubo (produccion), extendido fuera del rango de perfiles con el promedio de los 4 pozos
    m_p=lfm([p],None); m_all=lfm(names,None)
    okp=pozos[p]['ok']
    m_loc=[np.where((t>=t[okp][0])&(t<=t[okp][-1]),a_,b_) for a_,b_ in zip(m_p,m_all)]
    m_loc=[uniform_filter1d(x,30) for x in m_loc]
    Zp=np.zeros((ni,nj,n));Zs=np.zeros_like(Zp);Rh=np.zeros_like(Zp)
    for i in range(ni):
        for j in range(nj):
            k=int(lag[i,j]); m0=np.concatenate([np.roll(x,k)[ia:ib] for x in m_loc])
            d=np.concatenate([c[i,j,ia:ib] for c in cubes])
            m=m0+K@(d-Gm@m0)
            Zp[i,j],Zs[i,j],Rh[i,j]=np.exp(m[:n]),np.exp(m[n:2*n]),np.exp(m[2*n:])
    VpVs=Zp/Zs
    ref_f=glob.glob(f'{P}/{p}_near_stack_il*.sgy')[0]
    for nom,cub in [('Zp',Zp),('Zs',Zs),('rho',Rh),('VpVs',VpVs)]:
        escribir(f'{OUT}/{p}_{nom}.sgy',cub,ref_f)
    # residuo de datos
    dres=[]
    for vi,c in enumerate(cubes):
        pass
    resumen[p]=dict(shift=kt*4,lag=(lag.min()*4,lag.max()*4),Zp=(np.percentile(Zp,5),np.percentile(Zp,95)),VpVs=(np.percentile(VpVs,5),np.percentile(VpVs,95)))
    np.savez_compressed(f'{OUT}/{p}_resultado.npz',Zp=Zp,Zs=Zs,rho=Rh,VpVs=VpVs,lag=lag,shift=kt*4,t=t[ia:ib])
    print(f'{p:11s} shift {kt*4:+d} ms | buzamiento {lag.min()*4:+.0f}..{lag.max()*4:+.0f} ms en el cubo | Zp p5-p95 {np.percentile(Zp,5):.0f}-{np.percentile(Zp,95):.0f} | Vp/Vs p5-p95 {np.percentile(VpVs,5):.2f}-{np.percentile(VpVs,95):.2f} | {time.time()-t0:.0f} s')

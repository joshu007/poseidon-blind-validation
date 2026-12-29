# Autopicking de horizonte (maximo de amplitud de polaridad dada), crecimiento de region con prioridad por amplitud
import numpy as np, heapq, time, sys
from scipy.ndimage import uniform_filter, median_filter
from scipy.interpolate import RegularGridInterpolator
t=np.load('t.npy'); full=np.load('full_stack_agc.npy',mmap_mode='r')
ni,nj,nt=full.shape; ST=2
t_seed=float(sys.argv[1]); pol=float(sys.argv[2]); nombre=sys.argv[3]
gi=np.arange(0,ni,ST); gj=np.arange(0,nj,ST); NI,NJ=len(gi),len(gj)
D=np.zeros((NI,NJ,nt),np.float32)
for ii,i in enumerate(gi): D[ii]=np.asarray(full[i,gj,:])*pol
D=uniform_filter(D,(3,3,1))
def pick(tr,k0,w=2):
    lo,hi=max(k0-w,1),min(k0+w,nt-2); k=lo+int(np.argmax(tr[lo:hi+1]))
    if 0<k<nt-1:
        d=(tr[k-1]-tr[k+1])/(2*(tr[k-1]-2*tr[k]+tr[k+1])+1e-12); d=float(np.clip(d,-.5,.5))
    else: d=0.
    return k,k+d,tr[k]
s=(800//ST,167//ST); k0=int(np.argmin(abs(t-t_seed)))
k,ks,amp=pick(D[s],k0,3)
H=np.full((NI,NJ),np.nan); A=np.zeros((NI,NJ)); K=np.zeros((NI,NJ),int); H[s]=ks; K[s]=k; A[s]=amp
heap=[(-amp,)+s]; done=np.zeros((NI,NJ),bool); t0=time.time()
while heap:
    _,i,j=heapq.heappop(heap)
    if done[i,j]: continue
    done[i,j]=True
    for di,dj in ((1,0),(-1,0),(0,1),(0,-1)):
        a,b=i+di,j+dj
        if 0<=a<NI and 0<=b<NJ and not done[a,b]:
            k,ks,amp=pick(D[a,b],K[i,j],2)
            if amp>A[a,b] and amp>0:
                A[a,b]=amp; H[a,b]=ks; K[a,b]=k; heapq.heappush(heap,(-amp,a,b))
H=median_filter(np.where(np.isnan(H),np.nanmedian(H),H),3)
f=RegularGridInterpolator((gi,gj),H,bounds_error=False,fill_value=None)
I,J=np.meshgrid(np.arange(ni),np.arange(nj),indexing='ij')
HT=t[0]+f(np.stack([I.ravel(),J.ravel()],1)).reshape(ni,nj)*0.004
np.save(f'horizonte_{nombre}.npy',HT.astype(np.float32))
wells={'Poseidon-1':(800,167),'Poseidon-2':(476,114),'Boreas-1':(612,33),'Kronos-1':(30,500)}
print(f'{nombre}: semilla {t_seed:.3f} s pol {pol:+.0f} -> {time.time()-t0:.0f} s, amplitud media {A[A>0].mean():.2f}, nodos sin pick {np.isnan(A).sum()}')
print('   en pozos: '+'  '.join(f'{p} {HT[i,j]:.3f}' for p,(i,j) in wells.items())+f' | rango {HT.min():.3f}-{HT.max():.3f} s')

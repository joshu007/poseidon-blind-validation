import numpy as np, heapq, time
from scipy.ndimage import uniform_filter, median_filter
from scipy.interpolate import RegularGridInterpolator
t=np.load('t.npy'); full=np.load('full_stack_agc.npy',mmap_mode='r'); ni,nj,nt=full.shape; ST=2
P1=np.load('../amarre_poseidon1/amarre_poseidon1.npz')
mont={'Poseidon-1':float(np.interp(4620.0,P1['z'],P1['twt'])),'Poseidon-2':3.107,'Boreas-1':3.0913,'Kronos-1':3.053}
wells={'Poseidon-1':(800,167),'Poseidon-2':(476,114),'Boreas-1':(612,33),'Kronos-1':(30,500)}
OFF=3.104-mont['Poseidon-1']        # evento seguido = Montara + OFF (definido en Poseidon-1)
gi=np.arange(0,ni,ST); gj=np.arange(0,nj,ST); NI,NJ=len(gi),len(gj)
D=np.zeros((NI,NJ,nt),np.float32)
for ii,i in enumerate(gi): D[ii]=np.asarray(full[i,gj,:])
D=uniform_filter(D,(3,3,1))
def pick(tr,k0,w=2):
    lo,hi=max(k0-w,1),min(k0+w,nt-2); k=lo+int(np.argmax(tr[lo:hi+1]))
    d=(tr[k-1]-tr[k+1])/(2*(tr[k-1]-2*tr[k]+tr[k+1])+1e-12); return k,k+float(np.clip(d,-.5,.5)),tr[k]
def seguir(seeds):
    H=np.full((NI,NJ),np.nan); A=np.full((NI,NJ),-np.inf); K=np.zeros((NI,NJ),int); heap=[]; done=np.zeros((NI,NJ),bool)
    for p in seeds:
        s=(wells[p][0]//ST,wells[p][1]//ST); k0=int(np.argmin(abs(t-(mont[p]+OFF))))
        k,ks,amp=pick(D[s],k0,3); H[s]=ks; K[s]=k; A[s]=1e30; heap.append((-1e30,)+s)
    while heap:
        _,i,j=heapq.heappop(heap)
        if done[i,j]: continue
        done[i,j]=True
        for di,dj in ((1,0),(-1,0),(0,1),(0,-1)):
            a,b=i+di,j+dj
            if 0<=a<NI and 0<=b<NJ and not done[a,b]:
                k,ks,amp=pick(D[a,b],K[i,j],2)
                if amp>A[a,b]: A[a,b]=amp; H[a,b]=ks; K[a,b]=k; heapq.heappush(heap,(-amp,a,b))
    H=median_filter(H,3)
    f=RegularGridInterpolator((gi,gj),H,bounds_error=False,fill_value=None)
    I,J=np.meshgrid(np.arange(ni),np.arange(nj),indexing='ij')
    return t[0]+f(np.stack([I.ravel(),J.ravel()],1)).reshape(ni,nj)*0.004
print(f'evento = Montara + {1000*OFF:.1f} ms; picks esperados:',{p:round(mont[p]+OFF,3) for p in wells})
errs=[]
for p in wells:
    H=seguir([q for q in wells if q!=p]); e=1000*(H[wells[p]]-OFF-mont[p]); errs.append(e)
    print(f'  LOO sin {p:11s}: Montara predicho {H[wells[p]]-OFF:.3f} vs real {mont[p]:.3f} -> error {e:+.1f} ms')
print('  error medio absoluto LOO: %.1f ms'%np.mean(np.abs(errs)))
H=seguir(list(wells)); np.save('horizonte_final.npy',H.astype(np.float32))
print('horizonte final: %.3f-%.3f s; en pozos:'%(H.min(),H.max()),{p:round(float(H[w]),3) for p,w in wells.items()})

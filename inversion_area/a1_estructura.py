# Seguimiento estructural por crecimiento de region en grilla decimada, desfases sub-muestra acumulados vecino a vecino.
import numpy as np, heapq, time
from scipy.ndimage import uniform_filter, zoom
from scipy.interpolate import RegularGridInterpolator
t=np.load('t.npy'); full=np.load('full_stack_agc.npy',mmap_mode='r')
ni,nj,nt=full.shape; ST=5
a=np.searchsorted(t,2.95); b=np.searchsorted(t,3.40)
gi=np.arange(0,ni,ST); gj=np.arange(0,nj,ST); NI,NJ=len(gi),len(gj)
# trazas promedio 3x3 en cada nodo
tr=np.zeros((NI,NJ,b-a),np.float32)
for ii,i in enumerate(gi):
    blk=np.asarray(full[max(i-1,0):i+2,:,a:b]).mean(0)
    for jj,j in enumerate(gj): tr[ii,jj]=blk[max(j-1,0):j+2].mean(0)
tr*=np.hanning(b-a)[None,None,:]
def lagsub(x,y,maxk=8):
    c=np.correlate(y,x,'full'); L=np.arange(-len(x)+1,len(x)); m=np.abs(L)<=maxk; c=c[m]; L=L[m]; k=np.argmax(c)
    if 0<k<len(c)-1:
        d=(c[k-1]-c[k+1])/(2*(c[k-1]-2*c[k]+c[k+1])); lk=L[k]+d
    else: lk=L[k]
    return lk, c[k]/(np.linalg.norm(x)*np.linalg.norm(y)+1e-12)
wells={'Poseidon-1':(800,167),'Poseidon-2':(476,114),'Boreas-1':(612,33),'Kronos-1':(30,500)}
s0=(int(round(800/ST)),int(round(167/ST)))
lag=np.full((NI,NJ),np.nan); q=np.zeros((NI,NJ)); lag[s0]=0; done=np.zeros((NI,NJ),bool); heap=[(-1.0,)+s0]
t0=time.time()
while heap:
    _,i,j=heapq.heappop(heap)
    if done[i,j]: continue
    done[i,j]=True
    for di,dj in ((1,0),(-1,0),(0,1),(0,-1)):
        a_,b_=i+di,j+dj
        if 0<=a_<NI and 0<=b_<NJ and not done[a_,b_]:
            lk,c=lagsub(tr[i,j],tr[a_,b_])
            if c>q[a_,b_]:
                q[a_,b_]=c; lag[a_,b_]=lag[i,j]+lk; heapq.heappush(heap,(-c,a_,b_))
print(f'seguimiento: {time.time()-t0:.0f} s; correlacion vecinal media {np.nanmean(q[q>0]):.2f}, p10 {np.percentile(q[q>0],10):.2f}')
lag=uniform_filter(lag,3)
f=RegularGridInterpolator((gi,gj),lag,bounds_error=False,fill_value=None)
I,J=np.meshgrid(np.arange(ni),np.arange(nj),indexing='ij')
LAG=f(np.stack([I.ravel(),J.ravel()],1)).reshape(ni,nj).astype(np.float32)   # en muestras (4 ms)
np.save('lag_estructural.npy',LAG); np.save('calidad_seguimiento.npy',q)
# verificacion independiente con tope Montara (informes): diferencia de tiempo respecto a Poseidon-1
P1=np.load('../amarre_poseidon1/amarre_poseidon1.npz'); mont={'Poseidon-1':float(np.interp(4620.0,P1['z'],P1['twt'])),'Poseidon-2':3.107,'Boreas-1':3.0913,'Kronos-1':3.053}
print('pozo         desfase seguido  vs  Montara(pozo)-Montara(P1)')
for p,(i,j) in wells.items():
    print(f'{p:11s} {LAG[i,j]*4:+7.1f} ms        {1000*(mont[p]-mont["Poseidon-1"]):+7.1f} ms')
print('rango del desfase en el area: %.0f a %.0f ms'%(LAG.min()*4,LAG.max()*4))

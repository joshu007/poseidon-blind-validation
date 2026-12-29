# -*- coding: utf-8 -*-
"""AVO Poseidon - paso 1: pozos, ondicula, ganancias por stack, fisica de rocas (Gassmann), A/B en el area."""
import os, sys, numpy as np
H=os.path.dirname(os.path.abspath(__file__)); P=os.path.dirname(H)
sys.path.insert(0,f'{P}/inversion'); os.chdir(f'{P}/inversion')
from datos_pozos import cargar, sismica, t
from scipy.linalg import solve
pozos=cargar(); S=sismica(pozos); names=list(pozos); vols=['near_stack','mid_stack','far_stack']; TH=np.array([15.,25.,35.])
s2=np.sin(np.deg2rad(TH))**2
win={p:(np.where(d['ok']&(t>=2.95)&(t<=3.40))[0][[0,-1]]+[3,-3]) for p,d in pozos.items()}
tr=lambda p,v: S[p][v][29:32,29:32].mean((0,1))
cc=lambda x,y: np.corrcoef(x,y)[0,1]
def AB_logs(d):
    vp,vs,rho=d['vp'],d['vs'],d['rho']; k=np.nanmedian((vs/vp)**2)
    dl=lambda x: np.r_[0,np.diff(np.log(x))]
    A=0.5*(dl(vp)+dl(rho)); B=0.5*dl(vp)-2*k*(2*dl(vs)+dl(rho))
    return np.nan_to_num(A),np.nan_to_num(B),k
R={}
for p in names:
    A,B,k=AB_logs(pozos[p]); R[p]={'A':A,'B':B,'th':{th:A+B*np.sin(np.deg2rad(th))**2 for th in TH}}
NW=31; hw=15
def G(r,a,b): return np.stack([r[a-(j-hw):b-(j-hw)] for j in range(NW)],1)
# 1) desplazamiento por pozo (near, +-16 ms) y ondicula near conjunta (forma comun)
def wavelet(sh,v='near_stack',th=15.):
    Am=np.zeros((NW,NW)); y=np.zeros(NW)
    for p in names:
        a,b=win[p]; M=G(np.roll(R[p]['th'][th],sh.get(p,0)),a,b); Am+=M.T@M; y+=M.T@tr(p,v)[a:b]
    tap=np.hanning(NW+2)[1:-1]; return solve(Am+0.1*np.trace(Am)/NW*np.diag(1/tap**2),y)
sh={}
for it in range(2):
    w=wavelet(sh)
    for p in names:
        a,b=win[p]; sy=np.convolve(R[p]['th'][15.],w,'same')
        sh[p]=max(range(-4,5),key=lambda k: cc(np.roll(sy,k)[a:b],tr(p,'near_stack')[a:b]))
w=wavelet(sh); wn=w/np.abs(w).max()
print('shifts (ms):',{p:4*sh[p] for p in names}, '| lobulo dominante near:',np.argmax(abs(w)),np.sign(w[np.argmax(abs(w))]))
# 2) ganancia de cada stack con forma de ondicula comun: s_k ~ g_k * (wn * R_thk)
g={}
for v,th in zip(vols,TH):
    num=den=0
    for p in names:
        a,b=win[p]; sy=np.roll(np.convolve(R[p]['th'][th],wn,'same'),sh[p])[a:b]; s=tr(p,v)[a:b]; num+=s@sy; den+=sy@sy
    g[v]=num/den
    print(f'{v}: ganancia {g[v]:.4g}  | r por pozo',{p:round(cc(np.roll(np.convolve(R[p]["th"][th],wn,"same"),sh[p])[win[p][0]:win[p][1]],tr(p,v)[win[p][0]:win[p][1]]),2) for p in names})
# 3) A,B sismicos en el area (LS sobre los 3 stacks normalizados)
os.chdir(f'{P}/inversion_area')
D={v:np.load(f'{v}.npy',mmap_mode='r') for v in vols}; ni,nj,nt=D['near_stack'].shape
X=np.stack([np.ones(3),s2],1); Pinv=np.linalg.pinv(X)   # (2,3)
Aout=np.lib.format.open_memmap(f'{H}/A_area.npy','w+',np.float32,(ni,nj,nt)); Bout=np.lib.format.open_memmap(f'{H}/B_area.npy','w+',np.float32,(ni,nj,nt))
for i0 in range(0,ni,60):
    sl=slice(i0,min(ni,i0+60)); d=np.stack([np.asarray(D[v][sl])/g[v] for v in vols],-1)  # (...,3)
    ab=d@Pinv.T; Aout[sl]=ab[...,0]; Bout[sl]=ab[...,1]
Aout.flush(); Bout.flush()
np.savez(f'{H}/calibracion.npz',w=wn,g=np.array([g[v] for v in vols]),TH=TH,sh=np.array([sh[p] for p in names]),names=np.array(names))
print('A/B area listos',ni,nj,nt)

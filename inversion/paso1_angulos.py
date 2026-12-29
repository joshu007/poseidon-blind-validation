import numpy as np, sys; sys.path.insert(0,'.')
from datos_pozos import *
from scipy.linalg import solve
pozos=cargar(); S=sismica(pozos)
for p,d in pozos.items():
    ok=d['ok']&(t>=2.9)&(t<=3.45); print(f"{p:11s} muestras elasticas {ok.sum()} ({t[ok][0]:.3f}-{t[ok][-1]:.3f} s), Vs rellenado {100*d['vs_rellenado'][ok].mean():.0f}%")
win={p:(np.where(d['ok']&(t>=2.95)&(t<=3.40))[0][[0,-1]]+[3,-3]) for p,d in pozos.items()}
NW=31; hw=15
def G(r,a,b): return np.stack([r[a-(j-hw):b-(j-hw)] for j in range(NW)],1)
def wav(R,tr_wells,v,eps=0.1):
    A=np.zeros((NW,NW)); y=np.zeros(NW)
    for p in tr_wells:
        a,b=win[p]; M=G(R[p],a,b); s=S[p][v][29:32,29:32].mean((0,1))[a:b]; A+=M.T@M; y+=M.T@s
    tap=np.hanning(NW+2)[1:-1]; return solve(A+eps*np.trace(A)/NW*np.diag(1/tap**2),y)
cc=lambda x,y: np.corrcoef(x,y)[0,1]
names=list(pozos); res={}
for v in ['near_stack','mid_stack','far_stack']:
    out=[]
    for th in range(0,47,3):
        R={p:aki(d['vp'],d['vs'],d['rho'],th) for p,d in pozos.items()}
        rs=[]
        for p in names:
            w=wav(R,[q for q in names if q!=p],v); a,b=win[p]; s=S[p][v][29:32,29:32].mean((0,1))
            rs.append(max(cc(np.roll(np.convolve(R[p],w,'same'),k)[a:b],s[a:b]) for k in range(-3,4)))
        out.append((th,np.mean(rs),rs))
    best=max(out,key=lambda x:x[1]); res[v]=best[0]
    print(f'\n{v}: angulo efectivo {best[0]} deg (r ciego medio {best[1]:.3f})')
    print('   theta: '+' '.join(f'{o[0]}:{o[1]:.2f}' for o in out))
np.save('angulos_efectivos.npy',res)

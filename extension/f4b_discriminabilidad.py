# Discriminabilidad gas/salmuera a escala de muestra: |d| / sigma_posterior en la direccion d (y en Vp/Vs), por pozo ciego (a priori EMP y RPF)
import os,numpy as np
EXT=os.path.dirname(os.path.abspath(__file__)); s=open(f'{EXT}/f4_prior_fisica_rocas.py').read().split("res={}; c=slice")[0]
s=s.replace("EXT=os.path.dirname(os.path.abspath(__file__))",f"EXT='{EXT}'"); exec(s)
c=slice(10,n-10); out={}
for modo in ['EMP','RPF']:
    for p in names:
        tr=[q for q in names if q!=p]; Gm,K,Cm,C3=calibrar_m(tr,modo); Cp=Cm-K@Gm@Cm
        def sd(u,C): U=np.kron(u[None,:],np.eye(n)); return np.sqrt(np.mean(np.diag(U@C@U.T)[c]))
        u=d_fl/np.linalg.norm(d_fl); v=np.array([1.,-1,0])
        r=(np.linalg.norm(d_fl),sd(u,Cm),sd(u,Cp),abs(d_fl[0]-d_fl[1]),sd(v,Cm),sd(v,Cp))
        out[(modo,p)]=r
        print(f'{modo} {p:11s} |d|={r[0]:.3f} sd_prior={r[1]:.3f} sd_post={r[2]:.3f} -> d\'={r[0]/r[2]:.2f} | dlnVpVs={r[3]:.3f} sd prior {r[4]:.3f} post {r[5]:.3f} -> d\'={r[3]/r[5]:.2f}')
np.save(f'{EXT}/f4b_discriminabilidad.npy',out,allow_pickle=True)

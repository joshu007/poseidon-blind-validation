# -*- coding: utf-8 -*-
"""Revision: nulo amplio (300 trazas a 0.6-3 km, volumenes del area) para el amarre multipozo ciego (Tabla III) y para A/B AVO (Tabla V)."""
import os, numpy as np
R=os.path.dirname(os.path.abspath(__file__)); P=os.path.dirname(R); IA=f'{P}/inversion_area'
os.chdir(f'{P}/amarre_multipozo')
src=open('amarre_multipozo.py').read().split('names=list(pozos)')[0].replace("H=os.path.dirname(os.path.abspath(__file__))",f"H='{P}/amarre_multipozo'")
exec(src); names=list(pozos)
tA=np.load(f'{IA}/t.npy'); off=int(round((tA[0]-t[0])/0.004)); NT=t.size
AV={v:np.load(f'{IA}/{v}.npy',mmap_mode='r') for v in vols}; ni,nj,_=AV['near_stack'].shape
wells={'Poseidon-1':(800,167),'Poseidon-2':(476,114),'Boreas-1':(612,33),'Kronos-1':(30,500)}
rng=np.random.default_rng(2); dx,dy=18.75,12.5
def ring(p,N=300):
    i,j=wells[p]; I,J=np.meshgrid(np.arange(1,ni-1),np.arange(1,nj-1),indexing='ij'); d=np.hypot((I-i)*dx,(J-j)*dy)
    c=np.argwhere((d>=600)&(d<=3000))+1; return c[rng.choice(len(c),min(N,len(c)),replace=False)]
def emb(x): y=np.zeros(NT); y[off:off+x.size]=x; return y
RING={p:ring(p) for p in names}
print('== amarre multipozo ciego, nulo 300 trazas ==')
filas=[]
for v in vols:
    w_all=wavelet(names,v,{}); sh={p:score(p,w_all,v)[1]//4 for p in names}
    for p in names:
        w=wavelet([q for q in names if q!=p],v,sh); r,k=score(p,w,v)
        nul=np.array([score(p,w,v,trace=emb(np.asarray(AV[v][a,b])))[0] for a,b in RING[p]])
        pe=(1+(nul>=r).sum())/(len(nul)+1); filas.append((v,p,r,np.percentile(nul,90),pe,k))
        print(f'  {v:15s} {p:11s} r={r:.2f}  p90={np.percentile(nul,90):.2f}  p={pe:.3f}  shift {k:+d} ms  ventana {(win[p][1]-win[p][0])*4} ms')
np.save(f'{R}/r2_amarre.npy',np.array(filas,dtype=object))
# ---- AVO A/B
os.chdir(f'{P}/inversion'); H_=f'{P}/avo'
exec(open(f'{H_}/avo_comun.py').read().replace("H=os.path.dirname(os.path.abspath(__file__)); P=os.path.dirname(H)",f"H='{H_}'; P='{P}'"))
X=np.stack([np.ones(3),s2],1); Pinv=np.linalg.pinv(X); vols3=['near_stack','mid_stack','far_stack']
def calib(train):
    Am=np.zeros((NW,NW)); y=np.zeros(NW)
    for q in train:
        a,b=win[q]; M=G(np.roll(R_[q]['th'][15.],sh[q]),a,b); Am+=M.T@M; y+=M.T@tr(q,'near_stack')[a:b]
    tap=np.hanning(NW+2)[1:-1]; w_=solve(Am+0.1*np.trace(Am)/NW*np.diag(1/tap**2),y); w_=w_/np.abs(w_).max(); gg=[]
    for v,th in zip(vols3,TH):
        num=den=0
        for q in train:
            a,b=win[q]; sy=np.roll(np.convolve(R_[q]['th'][th],w_,'same'),sh[q])[a:b]; s=tr(q,v)[a:b]; num+=s@sy; den+=sy@sy
        gg.append(num/den)
    return w_,np.array(gg)
R_=R  # diccionario de reflectividades del modulo comun
print('== AVO A/B ciego, nulo 300 trazas ==')
filasA=[]
for p in names:
    w_,gg=calib([q for q in names if q!=p]); a,b=win[p]
    synA=np.roll(np.convolve(R_[p]['A'],w_,'same'),sh[p])[a:b]; synB=np.roll(np.convolve(R_[p]['B'],w_,'same'),sh[p])[a:b]
    abw=np.stack([np.stack([S[p][v][i,j]/g_ for v,g_ in zip(vols3,gg)],-1)@Pinv.T for i in (29,30,31) for j in (29,30,31)]).mean(0)
    rA,rB=cc(abw[a:b,0],synA),cc(abw[a:b,1],synB)
    def _res(y,x): X=np.c_[x,np.ones_like(x)]; return y-X@np.linalg.lstsq(X,y,rcond=None)[0]
    pcB=lambda dd: cc(_res(dd[a:b,1],synA),_res(synB,synA)); rP=pcB(abw); nP=[]
    nA=[];nB=[]
    for ii,jj in RING[p]:
        d=np.stack([emb(np.asarray(AV[v][ii,jj]))/g_ for v,g_ in zip(vols3,gg)],-1)@Pinv.T; nA.append(cc(d[a:b,0],synA)); nB.append(cc(d[a:b,1],synB)); nP.append(pcB(d))
    nA,nB=np.array(nA),np.array(nB); pA=(1+(nA>=rA).sum())/(len(nA)+1); pB=(1+(nB>=rB).sum())/(len(nB)+1)
    print('PARTIAL_B',p,'%.2f p=%.3f'%(rP,(1+(np.array(nP)>=rP).sum())/(len(nP)+1)))
    filasA.append((p,(b-a)*4,rA,np.percentile(nA,90),pA,rB,np.percentile(nB,90),pB))
    print(f'  {p:11s} ventana {(b-a)*4} ms | A {rA:.2f} (p90 {np.percentile(nA,90):.2f}, p={pA:.3f}) | B {rB:.2f} (p90 {np.percentile(nB,90):.2f}, p={pB:.3f})')
np.save(f'{R if isinstance(R,str) else H_}/r2_avo.npy',np.array(filasA,dtype=object))

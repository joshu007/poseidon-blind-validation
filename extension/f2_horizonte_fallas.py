# -*- coding: utf-8 -*-
"""Paso 2b: superficie estructural por aplanamiento global de minimos cuadrados (tipo Lomask et al. 2006) con correlacion
de salto a traves de fallas: desfase entre nodos vecinos por correlacion cruzada en ventana LARGA (600 ms, +-MAXL muestras),
peso = calidad de correlacion, y anclaje a Montara en los pozos de entrenamiento. Validacion LOO del tiempo de Montara."""
import numpy as np, time, sys
from scipy.sparse import coo_matrix, vstack as svstack
from scipy.sparse.linalg import lsqr
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import uniform_filter
IA='../inversion_area'; t=np.load(f'{IA}/t.npy'); full=np.load(f'{IA}/full_stack_agc.npy',mmap_mode='r'); ni,nj,nt=full.shape
P1=np.load('../amarre_poseidon1/amarre_poseidon1.npz')
mont={'Poseidon-1':float(np.interp(4620.0,P1['z'],P1['twt'])),'Poseidon-2':3.107,'Boreas-1':3.0913,'Kronos-1':3.053}
wells={'Poseidon-1':(800,167),'Poseidon-2':(476,114),'Boreas-1':(612,33),'Kronos-1':(30,500)}
def nodos(ST):
    gi=np.arange(0,ni,ST); gj=np.arange(0,nj,ST)
    tr=np.zeros((len(gi),len(gj),nt),np.float32)
    for ii,i in enumerate(gi):
        blk=np.asarray(full[max(i-1,0):i+2]).mean(0)
        tr[ii]=uniform_filter(blk,(3,1))[gj]
    tr=tr-tr.mean(2,keepdims=True); tr*=np.hanning(nt)[None,None,:]
    return gi,gj,tr
def lag_pares(X,Y,MAXL):
    """correlacion cruzada normalizada X vs Y para lags -MAXL..MAXL; devuelve lag sub-muestra y coef."""
    nx=np.linalg.norm(X,axis=-1)*np.linalg.norm(Y,axis=-1)+1e-9
    C=np.stack([ (X[...,max(0,-L):nt-max(0,L)]*Y[...,max(0,L):nt-max(0,-L)]).sum(-1)/nx for L in range(-MAXL,MAXL+1)],-1)
    k=np.argmax(C,-1); kk=np.clip(k,1,2*MAXL-1)
    c0=np.take_along_axis(C,kk[...,None]-1,-1)[...,0]; c1=np.take_along_axis(C,kk[...,None],-1)[...,0]; c2=np.take_along_axis(C,kk[...,None]+1,-1)[...,0]
    d=np.clip((c0-c2)/(2*(c0-2*c1+c2)-1e-12),-.5,.5); d=np.where(k==kk,d,0)
    return (k-MAXL+d).astype(np.float32), np.take_along_axis(C,k[...,None],-1)[...,0]
def superficie(ST,MAXL,POW,anclas,Wa=1e3):
    gi,gj,tr=G[ST]; NI,NJ=len(gi),len(gj); idx=np.arange(NI*NJ).reshape(NI,NJ)
    rows=[];cols=[];vals=[];rhs=[];w=[]; r=0
    for (A,B,(LG,C)) in [(idx[:-1],idx[1:],E[(ST,MAXL)][0]),(idx[:,:-1],idx[:,1:],E[(ST,MAXL)][1])]:
        a=A.ravel(); b=B.ravel(); lg=LG.ravel(); ww=np.clip(C.ravel(),0,1)**POW; m=a.size
        rr=np.arange(r,r+m); rows+= [rr,rr]; cols+=[b,a]; vals+=[ww,-ww]; rhs.append(ww*lg*0.004); r+=m
    for p in anclas:
        i,j=wells[p]; k=idx[int(round(i/ST)),int(round(j/ST))]
        rows.append(np.array([r])); cols.append(np.array([k])); vals.append(np.array([Wa])); rhs.append(np.array([Wa*mont[p]])); r+=1
    M=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(r,NI*NJ)).tocsr()
    h=lsqr(M,np.concatenate(rhs),atol=1e-10,btol=1e-10,iter_lim=20000,x0=np.full(NI*NJ,np.mean([mont[p] for p in anclas])))[0].reshape(NI,NJ)
    f=RegularGridInterpolator((gi,gj),h,bounds_error=False,fill_value=None)
    return f
G={}; E={}
if __name__=='__main__':
    res=[]
    for ST in (4,6):
        t0=time.time(); G[ST]=nodos(ST); gi,gj,tr=G[ST]
        for MAXL in (8,15,25):
            E[(ST,MAXL)]=(lag_pares(tr[:-1],tr[1:],MAXL),lag_pares(tr[:,:-1],tr[:,1:],MAXL))
            for POW in (2,4):
                errs={}
                for p in wells:
                    f=superficie(ST,MAXL,POW,[q for q in wells if q!=p]); i,j=wells[p]
                    errs[p]=1000*(float(f([[i,j]])[0])-mont[p])
                mae=np.mean(np.abs(list(errs.values()))); res.append((ST,MAXL,POW,errs,mae))
                print(f'ST={ST} MAXL={MAXL*4:3d} ms POW={POW}: '+'  '.join(f'{p} {e:+6.1f}' for p,e in errs.items())+f' | MAE {mae:5.1f} ms',flush=True)
        print(f'  ({time.time()-t0:.0f} s)')
    np.save('f2_variantes.npy',np.array(res,dtype=object))

import numpy as np
H=np.load('horizonte_volcanicas.npy'); ni,nj=H.shape
P1=np.load('../amarre_poseidon1/amarre_poseidon1.npz')
mont={'Poseidon-1':float(np.interp(4620.0,P1['z'],P1['twt'])),'Poseidon-2':3.107,'Boreas-1':3.0913,'Kronos-1':3.053}
wells={'Poseidon-1':(800,167),'Poseidon-2':(476,114),'Boreas-1':(612,33),'Kronos-1':(30,500)}
dx,dy=18.75,12.5
I,J=np.meshgrid(np.arange(ni),np.arange(nj),indexing='ij')
def correccion(ws):
    # residuo (Montara - horizonte) en pozos, interpolado por IDW (potencia 2) -> superficie suave
    r={p:mont[p]-H[wells[p]] for p in ws}
    num=np.zeros((ni,nj)); den=np.zeros((ni,nj))
    for p in ws:
        i,j=wells[p]; d2=((I-i)*dx)**2+((J-j)*dy)**2+500.**2
        num+=r[p]/d2; den+=1/d2
    return num/den
print('Montara (s):',{p:round(v,4) for p,v in mont.items()})
print('residuo Montara - horizonte seguido (ms):',{p:round(1000*(mont[p]-H[wells[p]]),1) for p in wells})
errs=[]
for p in wells:
    C=correccion([q for q in wells if q!=p]); pred=H[wells[p]]+C[wells[p]]
    errs.append(1000*(pred-mont[p])); print(f'  LOO {p:11s}: Montara predicho {pred:.3f} s vs real {mont[p]:.3f} s -> error {1000*(pred-mont[p]):+.1f} ms')
print('  error medio absoluto LOO: %.1f ms ; sin correccion (offset constante de P1): %s'%(np.mean(np.abs(errs)),
      {p:round(1000*(H[wells[p]]+mont['Poseidon-1']-H[wells['Poseidon-1']]-mont[p]),1) for p in wells}))
S=H+correccion(list(wells)); np.save('superficie_montara.npy',S.astype(np.float32))
print('superficie Montara final: %.3f-%.3f s'%(S.min(),S.max()))

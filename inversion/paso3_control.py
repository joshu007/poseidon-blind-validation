import numpy as np, sys; sys.argv=['x','15,25,35']
src=open('paso2_inversion.py').read().split('# ---------- validacion ciega ----------')[0]
exec(src)
from scipy.ndimage import uniform_filter1d
ANG=(15,25,35); orig=tr_pozo
posiciones=[None,(0,0),(0,60),(60,0),(60,60),(0,30),(60,30),(30,0),(30,60)]
for blind in names:
    train=[q for q in names if q!=blind]; vals=[]
    for pos in posiciones:
        if pos is None: globals()['tr_pozo']=orig
        else:
            i,j=pos; globals()['tr_pozo']=(lambda p,v,i=i,j=j,bl=blind: S[p][v][i,j] if p==bl else orig(p,v))
        r=invertir(blind,train,ANG); a,b=r['a'],r['b']; Lb=logs(blind); ok=pozos[blind]['ok'][a:b]
        band=lambda x: uniform_filter1d(np.where(np.isfinite(x),x,np.nanmean(x)),3)
        rz=np.corrcoef((r['LP']-r['m0'][0])[ok],(band(Lb[0][a:b])-r['m0'][0])[ok])[0,1]
        rs=np.corrcoef((r['LS']-r['m0'][1])[ok],(band(Lb[1][a:b])-r['m0'][1])[ok])[0,1]
        vals.append((rz,rs))
    globals()['tr_pozo']=orig
    v=np.array(vals)
    print(f'{blind:11s} real: Zp {v[0,0]:.2f} Zs {v[0,1]:.2f} | nulo Zp media {v[1:,0].mean():.2f} max {v[1:,0].max():.2f} | nulo Zs media {v[1:,1].mean():.2f} max {v[1:,1].max():.2f}')

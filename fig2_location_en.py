import json, csv, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
g=json.load(open('geometria_poseidon.json')); cx,cy=g['cx'],g['cy']; i0,j0=g['inline'][0],g['crossline'][0]
xy=lambda il,xl: (cx[0]*(il-i0)+cx[1]*(xl-j0)+cx[2], cy[0]*(il-i0)+cy[1]*(xl-j0)+cy[2])
def box(a,b,c,d):
    p=[xy(a,c),xy(b,c),xy(b,d),xy(a,d),xy(a,c)]; return np.array(p)/1000
plt.rcParams.update({'font.size':8})
fig,ax=plt.subplots(figsize=(3.5,3.15))
s=box(*g['inline'],*g['crossline']); ax.plot(s[:,0],s[:,1],'k-',lw=1,label='Survey')
a=box(2380,3210,2170,2700); ax.fill(a[:,0],a[:,1],color='#1f5fa8',alpha=.2); ax.plot(a[:,0],a[:,1],color='#1f5fa8',lw=1.5,label='Inverted area')
used={'Poseidon-1','Poseidon-2','Kronos-1','Boreas-1'}
for r in csv.DictReader(open('pozos_en_grilla.csv')):
    if r['dentro']!='True': continue
    x,y=float(r['x'])/1000,float(r['y'])/1000; u=r['pozo'] in used
    ax.plot(x,y,'*' if u else 'o',color='#c8553d' if u else '#555',ms=8 if u else 3.5,mec='k' if u else None,mew=.5)
    off={'Poseidon-2':(-30,-14),'Kronos-1':(-36,5),'Boreas-1':(6,-11),'Poseidon-1':(6,3),'Zephyros-1':(4,-10),'Buffon-1':(-12,6),'Kontiki-1':(-10,-12),'Pharos-1':(4,4),'Proteus-1':(5,-6),'Poseidon-North-1':(-40,6)}.get(r['pozo'],(4,4))
    ax.annotate(r['pozo'],(x,y),xytext=off,textcoords='offset points',fontsize=7,fontweight='bold' if u else 'normal')
W={'Poseidon-1':(3180,2337),'Poseidon-2':(2856,2284),'Boreas-1':(2992,2203),'Kronos-1':(2410,2670)}
L=np.array([xy(*W[k]) for k in ['Kronos-1','Poseidon-2','Boreas-1','Poseidon-1']])/1000; ax.plot(L[:,0],L[:,1],'--',color='#c8553d',lw=1,label='Section (Fig. 4)')
x0,y0=440,8455; ax.plot([x0,x0+10],[y0,y0],'k-',lw=3); ax.text(x0+5,y0+2,'10 km',ha='center',fontsize=7)
ax.annotate('N',xy=(452,8536),xytext=(452,8528),ha='center',fontsize=8,fontweight='bold',arrowprops=dict(arrowstyle='-|>',color='k'))
ax.plot([],[],'*',color='#c8553d',mec='k',ms=7,label='Wells used'); ax.plot([],[],'o',color='#555',ms=5,label='Other wells')
ax.set_xlabel('Easting (km), MGA zone 51'); ax.set_ylabel('Northing (km)'); ax.set_aspect('equal'); ax.legend(fontsize=6.5,loc='upper left',frameon=False,handlelength=1.5,borderaxespad=0.3); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig('fig2_location_en.png',dpi=300); print('ok')

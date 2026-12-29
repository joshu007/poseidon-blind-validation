import json, csv, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
g=json.load(open('geometria_poseidon.json')); cx,cy=g['cx'],g['cy']; i0,j0=g['inline'][0],g['crossline'][0]
xy=lambda il,xl: (cx[0]*(il-i0)+cx[1]*(xl-j0)+cx[2], cy[0]*(il-i0)+cy[1]*(xl-j0)+cy[2])
def box(a,b,c,d):
    p=[xy(a,c),xy(b,c),xy(b,d),xy(a,d),xy(a,c)]; return np.array(p)/1000
plt.rcParams.update({'font.size':8})
fig,ax=plt.subplots(figsize=(3.5,3.15))
s=box(*g['inline'],*g['crossline']); h1,=ax.plot(s[:,0],s[:,1],'k-',lw=1,label='Survey')
a=box(2380,3210,2170,2700); ax.fill(a[:,0],a[:,1],color='#1f5fa8',alpha=.2); h2,=ax.plot(a[:,0],a[:,1],color='#1f5fa8',lw=1.5,label='Inverted area')
used={'Poseidon-1','Poseidon-2','Kronos-1','Boreas-1'}
# posicion de cada etiqueta en km (x, y, alineacion horizontal); los pozos usados llevan una linea guia
lab={'Poseidon-1':(431,8498,'left'),'Poseidon-2':(404,8471,'center'),'Boreas-1':(418,8463,'center'),'Kronos-1':(409.5,8489,'right'),
     'Poseidon-North-1':(427.5,8502.5,'right'),'Pharos-1':(437.5,8490.8,'center'),'Proteus-1':(429,8476.5,'center'),'Zephyros-1':(403.5,8479.5,'right'),
     'Torosa-1':(395.5,8466.5,'right'),'Buffon-1':(413,8521,'left'),'Kontiki-1':(406,8513,'center')}
for r in csv.DictReader(open('pozos_en_grilla.csv')):
    if r['dentro']!='True': continue
    x,y=float(r['x'])/1000,float(r['y'])/1000; u=r['pozo'] in used
    ax.plot(x,y,'*' if u else 'o',color='#c8553d' if u else '#555',ms=8 if u else 3.5,mec='k' if u else None,mew=.5,zorder=4)
    tx,ty,ha=lab.get(r['pozo'],(x+1,y+1,'left'))
    ax.annotate(r['pozo'],(x,y),xytext=(tx,ty),textcoords='data',ha=ha,va='center',fontsize=6.5,fontweight='bold' if u else 'normal',zorder=5,
                arrowprops=dict(arrowstyle='-',color='0.3',lw=0.5,shrinkA=1,shrinkB=3) if u else None)
W={'Poseidon-1':(3180,2337),'Poseidon-2':(2856,2284),'Boreas-1':(2992,2203),'Kronos-1':(2410,2670)}
L=np.array([xy(*W[k]) for k in ['Kronos-1','Poseidon-2','Boreas-1','Poseidon-1']])/1000; h3,=ax.plot(L[:,0],L[:,1],'--',color='#c8553d',lw=1,label='Section (Fig. S8)')
x0,y0=440,8455; ax.plot([x0,x0+10],[y0,y0],'k-',lw=3); ax.text(x0+5,y0+2,'10 km',ha='center',fontsize=7)
ax.annotate('N',xy=(452,8536),xytext=(452,8528),ha='center',fontsize=8,fontweight='bold',arrowprops=dict(arrowstyle='-|>',color='k'))
h4,=ax.plot([],[],'*',color='#c8553d',mec='k',ms=7,label='Wells used'); h5,=ax.plot([],[],'o',color='#555',ms=4,label='Other wells')
ax.set_xlim(350,463); ax.set_ylim(8443,8545)
ax.set_xlabel('Easting (km), MGA zone 51'); ax.set_ylabel('Northing (km)'); ax.set_aspect('equal'); ax.grid(alpha=.3)
lg=ax.legend(handles=[h1,h2,h3],fontsize=6,loc='upper left',frameon=False,handlelength=1.5,borderaxespad=0.3); ax.add_artist(lg)
ax.legend(handles=[h4,h5],fontsize=6,loc='lower left',frameon=False,handlelength=1.5,borderaxespad=0.3)
plt.tight_layout(); plt.savefig('fig2_location_en.png',dpi=300); print('ok')

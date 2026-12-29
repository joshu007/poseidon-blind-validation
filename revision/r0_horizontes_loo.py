# -*- coding: utf-8 -*-
"""Revision: horizontes seguidos dejando fuera cada pozo (para un LFM de area sin fuga del pozo ciego)."""
import os, numpy as np
R=os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.join(os.path.dirname(R),'inversion_area'))
src=open('a4_horizonte_multisemilla.py').read(); exec(src.split('errs=[]')[0])
out={}
for p in wells:
    out[p]=seguir([q for q in wells if q!=p]).astype(np.float32)
    print(p, 'error LOO %.1f ms'%(1000*(out[p][wells[p]]-OFF-mont[p])))
np.savez(f'{R}/horizontes_loo.npz',**{k.replace('-','_'):v for k,v in out.items()})

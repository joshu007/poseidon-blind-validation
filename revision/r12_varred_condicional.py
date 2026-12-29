# -*- coding: utf-8 -*-
"""Reduccion de varianza condicional (lnZs dado lnZp) y de promedios de 80 ms; calibracion con los 4 pozos, angulos nominales; ruido x0.25, x1, x4."""
import os, numpy as np
R=os.path.dirname(os.path.abspath(__file__)); IA=os.path.join(os.path.dirname(R),'inversion_area'); os.chdir(IA)
src=open('a5_inversion_area.py').read().split('# ---------------- validacion LOO')[0]
src=src.replace("K=Cm@Gm.T@np.linalg.inv(Gm@Cm@Gm.T+Ce); return Gm.astype(np.float32),K.astype(np.float32)",
 "Ce=Ce*NF; K=Cm@Gm.T@np.linalg.inv(Gm@Cm@Gm.T+Ce); return Gm,K,Cm")
NF=1.0; exec(src)
cc_=slice(10,n-10); PP_=slice(0,n); SS_=slice(n,2*n)
def cond(C): Css=C[SS_,SS_][cc_,cc_]; Csp=C[SS_,PP_][cc_,cc_]; Cpp=C[PP_,PP_][cc_,cc_]; return np.trace(Css-Csp@np.linalg.solve(Cpp,Csp.T))
def mean_var(C,blk,ee_): return ee_@C[blk,blk]@ee_
def vpvs(C): return C[PP_,PP_]+C[SS_,SS_]-C[PP_,SS_]-C[SS_,PP_]
for NF in (0.25,1.0,4.0):
    Gm,K,Cm=calibrar(names); Cp=Cm-K@Gm@Cm
    vrc=1-cond(Cp)/cond(Cm)
    ee_=np.zeros(n); i0=n//2-10; ee_[i0:i0+20]=1/20      # promedio de 80 ms en el centro
    vp80=1-mean_var(Cp,PP_,ee_)/mean_var(Cm,PP_,ee_); vv80=1-(ee_@vpvs(Cp)@ee_)/(ee_@vpvs(Cm)@ee_)
    vp=1-np.trace(Cp[PP_,PP_][cc_,cc_])/np.trace(Cm[PP_,PP_][cc_,cc_]); vv=1-np.trace(vpvs(Cp)[cc_,cc_])/np.trace(vpvs(Cm)[cc_,cc_]); vs=1-np.trace(Cp[SS_,SS_][cc_,cc_])/np.trace(Cm[SS_,SS_][cc_,cc_])
    print(f'ruido x{NF}: VR lnZp {vp:.2f} lnZs {vs:.2f} lnVpVs {vv:.2f} | lnZs|lnZp {vrc:.2f} | 80ms lnZp {vp80:.2f} lnVpVs {vv80:.2f}')

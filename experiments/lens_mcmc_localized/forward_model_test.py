import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/claude/mfc2_EA-EM_TDR')
import generate_synthetic_real_mirror as g, geometry_utils as gu
from emagpy import Problem
from emagpy.invertHelper import eca2Q
from t2 import data
bnds=gu.build_inversion_bnds([0.225],[True],[[0.01,300.0],[0.01,300.0]]); rng=np.random.default_rng(5)
lab=[425,1525,5325,18325,63025,92775]
def gen_csv(T,fm,noise,path):
    n=len(T); k=Problem(); mi=[np.asarray(T,float)]; di=[np.tile([0.225],(n,1))]; k.models=mi; k.depths=di
    eca=k.forward(forwardModel=fm,coils=g.GEM2_COILS,models=mi,depths=di)[0].values.reshape(n,-1)
    spread=float(np.mean((eca.max(axis=1)-eca.min(axis=1))/np.abs(eca).mean(axis=1))*100)
    if noise>0: eca=eca*(1+rng.normal(0,noise,eca.shape))
    q=np.zeros_like(eca)
    for c,coil in enumerate(g.GEM2_COILS):
        fr=float(coil.split('f')[1].split('h')[0]); q[:,c]=eca2Q(eca[:,c]/1e3,g.GEM2_COIL_SEP,fr)*1e6
    df=pd.DataFrame({'x':np.arange(n)*12.0+515500,'y':4468200.0,'elevation':467.0})
    for c,f in enumerate(lab): df['HCP1.66f%dh1_quad'%f]=q[:,c]
    df.to_csv(path,index=False); return spread
def invert(path,fm,start):
    k=Problem(); k.createSurvey(path,unit='ppm'); k.setInit(depths0=[0.225],conds0=list(start),fixedDepths=[True])
    k.invert(forwardModel=fm,method='L-BFGS-B',alpha=0.0707,beta=0,gamma=0,bnds=bnds,njobs=1); return np.asarray(k.models[0])
if __name__=='__main__':
    for ep in (1,4):
        f,T=data(ep,30)
        for fm in ('CS','FSlin','FSeq'):
            for noise in (0.0,0.03):
                try:
                    sp=gen_csv(T,fm,noise,'/tmp/fm.csv'); res=[]
                    for st in ([20,20],[100,100]):
                        m=invert('/tmp/fm.csv',fm,st); e=m-T; res.append((np.sqrt((e**2).mean(axis=0)),e.mean(axis=0)))
                    print(f'RESULT epoch {ep} gen+inv {fm:5s} noise {noise*100:.0f}% freq-spread {sp:5.2f}% | start [20,20]: RMSE/layer {res[0][0].round(2)} bias {res[0][1].round(2)} | start [100,100]: RMSE/layer {res[1][0].round(2)}',flush=True)
                except Exception as ex: print(f'RESULT epoch {ep} {fm} noise {noise*100:.0f}%: FAILED {type(ex).__name__}: {str(ex)[:100]}',flush=True)

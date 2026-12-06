import glob, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/claude/mfc2_EA-EM_TDR'); sys.path.insert(0,'/home/claude/samp')
import geometry_utils as gu
from emagpy import Problem
EP=['1_2020-08-04','4_2021-02-05','6_2021-08-05','7_2021-12-16']
RAW=['1_ALENTO_040820','4_ALENTO_050221','6_ALENTO_050821','7_ALENTO_161221']
A,M=0.5,3.0; bnds=gu.build_inversion_bnds([0.225],[True],[[0.01,300.0],[0.01,300.0]])
CFG={'L':('/tmp/exp3/L/d0p225_wslens','/tmp/mc/runs/0002*map'),'A':('/tmp/exp3/A/rampA','/tmp/exp2/A/runs/0003*map'),
     'B':('/tmp/exp3/B/rampB','/tmp/exp2/B/runs/0003*map'),'C':('/tmp/exp3/C/lensC','/tmp/exp2/C/runs/0003*map')}
def ready_csv(raw,path):
    df=pd.read_csv(raw,sep=';').rename(columns={'X':'x','Y':'y','GPSalt':'elevation'})
    df=df.rename(columns={c:'HCP1.66f%dh1_quad'%int(c.split('_')[1][:-2]) for c in df.columns if c.startswith('Q_')}); df.to_csv(path,index=False)
def cs_weights():
    k=Problem(); k.createSurvey('/tmp/ready_0.csv',unit='ppm')
    out=[]
    for m in ([[1.0,0.0]],[[0.0,1.0]]):
        k2=Problem(); k2.createSurvey('/tmp/ready_0.csv',unit='ppm'); n=len(k2.surveys[0].df)
        r=k2.forward(forwardModel='CS',models=[np.repeat(np.array(m,float),n,axis=0)],depths=[np.tile([0.225],(n,1))]); out.append(float(np.asarray(r[0][k2.coils].values).mean()))
    return out
def invert_rows(path):
    k=Problem(); k.createSurvey(path,unit='ppm'); eca=k.surveys[0].df[k.coils].values.mean(axis=1)
    k.setInit(depths0=[0.225],conds0=[20.0,20.0],fixedDepths=[True]); k.invert(forwardModel='CS',method='L-BFGS-B',alpha=0.0707,beta=0,gamma=0,bnds=bnds,njobs=1)
    return eca,np.asarray(k.models[0])
def load(n):
    base,mapdir=CFG[n]; O=glob.glob(mapdir)[0]+'/output_model'; tag=base.split('/')[-1]; GT=f'{base}/ground_truth/'
    ref=np.load(O+'/reference_grid.npz'); pos=np.load(O+'/tdr_train_positions.npy'); tim=np.load(O+'/tdr_train_times.npy'); lay=np.load(O+'/tdr_train_layers.npy'); th=np.load(O+'/tdr_train_theta.npy')
    D=[]
    for t,(e,r) in enumerate(zip(EP,RAW)):
        ready_csv(f'{base}/EMI_MFC2_synthetic/{r}.csv',f'/tmp/ready_{t}.csv'); eca,m=invert_rows(f'/tmp/ready_{t}.csv')
        xy=np.load(f'{GT}em_epoch{e}_xy.npy'); D.append(dict(eca=eca,m=m,xy=xy,ec_true=np.load(f'{GT}em_epoch{e}_ec_true.npy'),ss=np.load(f'{GT}em_epoch{e}_ws_sigma_s.npy'),sw=np.load(f'{GT}em_epoch{e}_ws_sigma_w.npy')))
    return ref,pos,tim,lay,th,D
if __name__=='__main__':
    ready_csv('/tmp/exp3/L/d0p225_wslens/EMI_MFC2_synthetic/1_ALENTO_040820.csv','/tmp/ready_0.csv'); w0,w1=cs_weights(); print('CS weights (layer0, layer1):',round(w0,4),round(w1,4),' sum',round(w0+w1,4))
    for n in 'LABC':
        ref,pos,tim,lay,th,D=load(n); rows=[]
        for c in sorted(set(pos)):
            for t in range(4):
                s=(pos==c)&(tim==t)
                if not (np.any(s&(lay==0)) and np.any(s&(lay==1))): continue
                d=D[t]; i=int(np.argmin(np.hypot(d['xy'][:,0]-ref['x'][c],d['xy'][:,1]-ref['y'][c])))
                rows.append((t,i,float(th[s&(lay==0)][0]),float(th[s&(lay==1)][0])))
        R=np.array(rows); T_=R[:,0].astype(int); I_=R[:,1].astype(int)
        eca=np.array([D[t]['eca'][i] for t,i in zip(T_,I_)]); mu=np.array([D[t]['m'][i] for t,i in zip(T_,I_)]); tr=np.array([D[t]['ec_true'][i] for t,i in zip(T_,I_)])
        K0=np.array([(D[t]['ss'][i,0]+D[t]['sw'][i,0]) for t,i in zip(T_,I_)])
        th0,th1=R[:,2],R[:,3]
        K_est=np.median(mu[:,1]*A/np.clip(th1,0.03,None)**M)                      # sum sigma_w+sigma_s from layer 1 (well determined)
        def con(K):
            e0=np.clip(np.clip(th0,0.03,None)**M*K/A,0.01,300.0); e1=np.clip((eca-w0*e0)/w1,0.01,300.0); return np.c_[e0,e1]
        def rep(nm,m):
            e=m-tr; print(f"   {nm:34s} layer0 RMSE {np.sqrt((e[:,0]**2).mean()):6.2f} bias {e[:,0].mean():+6.2f} | layer1 RMSE {np.sqrt((e[:,1]**2).mean()):5.2f} bias {e[:,1].mean():+5.2f}")
        print(f"\n=== {n}: {len(R)} station-epochs; K estimated from layer 1 = {K_est:.0f} (true layer-0 K mean {K0.mean():.0f}, range {K0.min():.0f}-{K0.max():.0f})")
        rep('unconstrained L-BFGS-B',mu); rep('TDR prior, K from layer 1',con(K_est)); rep('TDR prior, ORACLE K per point',con(K0))
        rep('mean of unconstrained & prior',0.5*(mu+con(K_est)))

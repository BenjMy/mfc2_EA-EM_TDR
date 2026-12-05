import sys, time, pickle, numpy as np, pandas as pd, random, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/claude/mfc2_EA-EM_TDR')
import geometry_utils as gu
from emagpy import Problem
from scipy.stats import spearmanr
E={1:'1_ALENTO_040820',4:'4_ALENTO_050221'}; GT={1:'1_2020-08-04',4:'4_2021-02-05'}
bnds=gu.build_inversion_bnds([0.225],[True],[[0.01,300.0],[0.01,300.0]])
def data(ep,n):
    df=pd.read_csv(f'/tmp/mirror/d0p225_wslens/EMI_MFC2_synthetic/{E[ep]}.csv',sep=';'); idx=np.linspace(5,len(df)-6,n).astype(int)
    sub=df.iloc[idx].rename(columns={'X':'x','Y':'y','GPSalt':'elevation'})
    sub=sub.rename(columns={c:'HCP1.66f%dh1_quad'%int(c.split('_')[1][:-2]) for c in sub.columns if c.startswith('Q_')})
    f=f'/tmp/sub_{ep}.csv'; sub.to_csv(f,index=False); G='/tmp/mirror/d0p225_wslens/ground_truth/em_epoch%s_'%GT[ep]
    th=np.load(G+'theta.npy'); ss=np.load(G+'ws_sigma_s.npy'); sw=np.load(G+'ws_sigma_w.npy'); return f,(th**3/0.5*(ss+sw))[idx]
def run(f,method,rep,alpha=0.1,seed=1):
    random.seed(seed); np.random.seed(seed)
    k=Problem(); k.createSurvey(f,unit='ppm'); k.setInit(depths0=[0.225],conds0=[20.0,20.0],fixedDepths=[True])
    t=time.time(); k.invert(forwardModel='CS',method=method,alpha=alpha,beta=0,gamma=0,bnds=bnds,rep=rep,njobs=1)
    m=np.asarray(k.models[0]); ps=np.asarray(k.pstds[0]) if getattr(k,'pstds',None) and len(k.pstds) else None
    if ps is not None and ps.size==0: ps=None
    return m,ps,time.time()-t
if __name__=='__main__':
    n=int(sys.argv[1]); specs=[(x.split(':')[0],int(x.split(':')[1])) for x in sys.argv[2:]]
    out=[]
    for meth,rep in specs:
        res=[]; tt=0
        for ep in (1,4):
            f,T=data(ep,n); m,ps,dt=run(f,meth,rep); tt+=dt; res.append((m,ps,T))
        M=np.vstack([r[0] for r in res]); T=np.vstack([r[2] for r in res]); err=M-T
        PS=np.vstack([r[1] for r in res]) if all(r[1] is not None for r in res) else None
        row=dict(method=meth,rep=rep,time=tt/(2*n),rmse=float(np.sqrt(np.mean(err**2))),bias=float(err.mean()),err=err,M=M,T=T,PS=PS)
        if PS is not None and PS.shape==err.shape and PS.std()>0:
            row.update(pstd=float(PS.mean()),cov=float(np.mean(np.abs(err)<2*PS)),rho=float(spearmanr(PS.ravel(),np.abs(err).ravel())[0]))
        out.append(row)
        print(f"{meth:9s} rep={rep:6d}  {row['time']*1000:7.1f} ms/pt  RMSE={row['rmse']:6.2f}  bias={row['bias']:+6.2f}"+(f"  pstd={row['pstd']:6.2f}  cover2sd={row['cov']:.2f}  rho={row['rho']:.2f}" if 'pstd' in row else ''),flush=True)
        pickle.dump(row,open(f'/tmp/samp_{meth}_{rep}.pkl','wb'))

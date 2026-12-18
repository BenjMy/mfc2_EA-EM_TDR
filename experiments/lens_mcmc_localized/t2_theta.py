import glob, pickle, numpy as np
from scipy.optimize import minimize_scalar
import t2_prior as tp
A,M=tp.A,tp.M; out={}
for n in 'LABC':
    base,mapdir=tp.CFG[n]; O=glob.glob(mapdir)[0]+'/output_model'; ref=np.load(O+'/reference_grid.npz'); GT=base+'/ground_truth/'
    ec0=np.load(O+'/ec_optimal.npy'); ec1=np.load(O+'/ec_optimal_layer0_refined.npy'); thc=np.load(O+'/theta_calc.npy')
    pos=np.load(O+'/tdr_train_positions.npy'); tim=np.load(O+'/tdr_train_times.npy'); lay=np.load(O+'/tdr_train_layers.npy'); th=np.load(O+'/tdr_train_theta.npy')
    THD,THN=[],[]
    for e in tp.EP:
        xy=np.load(f'{GT}em_epoch{e}_xy.npy'); nn=np.array([np.hypot(xy[:,0]-a,xy[:,1]-b).argmin() for a,b in zip(ref['x'],ref['y'])]); THD.append(np.load(f'{GT}em_epoch{e}_theta.npy')[nn]); THN.append(np.load(f'{GT}em_epoch{e}_theta_noisy.npy')[nn])
    THD,THN=np.array(THD),np.array(THN)
    def theta_of(ec,K): return np.clip((np.clip(ec,0.01,None)*A/K)**(1/M),0.02,0.5)
    def calib(ec,L):
        s=lay==L; e_obs=ec[tim[s],pos[s],L]; t_obs=th[s]; ok=np.isfinite(e_obs)
        f=lambda lk: np.mean((theta_of(e_obs[ok],np.exp(lk))-t_obs[ok])**2)
        return np.exp(minimize_scalar(f,bounds=(np.log(50),np.log(5000)),method='bounded').x)
    res={}
    for nm,ec in (('original EC',ec0),('refined EC',ec1)):
        thm=np.stack([theta_of(ec[...,L],calib(ec,L)) for L in (0,1)],axis=-1)
        ok=np.isfinite(thm)&np.isfinite(THD)
        res[nm]=[float(np.sqrt(np.mean((thm[...,L]-THD[...,L])[ok[...,L]]**2))) for L in (0,1)]+[float(np.sqrt(np.mean((thm[...,L]-THN[...,L])[ok[...,L]]**2))) for L in (0,1)]
        if nm=='refined EC': th_ref=thm
        else: th_orig=thm
    okp=np.isfinite(thc)&np.isfinite(THD); pipe=[float(np.sqrt(np.mean((thc[...,L]-THD[...,L])[okp[...,L]]**2))) for L in (0,1)]
    out[n]=dict(res=res,pipe=pipe,th_orig=th_orig,th_ref=th_ref,THD=THD,x=ref['x'],y=ref['y'])
    print(f"=== {n}: theta RMSE vs deterministic truth, layer 0 / layer 1 | vs noisy theta")
    print(f"   pipeline theta_calc (global per-horizon WS)  {pipe[0]:.4f} / {pipe[1]:.4f}")
    for nm,v in res.items(): print(f"   simple global WS on {nm:12s}         {v[0]:.4f} / {v[1]:.4f}   | {v[2]:.4f} / {v[3]:.4f}")
pickle.dump(out,open('/tmp/t2theta.pkl','wb'))

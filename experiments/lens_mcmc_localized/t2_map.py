import glob, pickle, numpy as np
import t2_prior as tp
A,M=tp.A,tp.M; W0W1=0.0777/0.5609
out={}
for n in 'LABC':
    base,mapdir=tp.CFG[n]; O=glob.glob(mapdir)[0]+'/output_model'; GT=base+'/ground_truth/'
    ref=np.load(O+'/reference_grid.npz'); pos=np.load(O+'/tdr_train_positions.npy'); tim=np.load(O+'/tdr_train_times.npy'); lay=np.load(O+'/tdr_train_layers.npy'); th=np.load(O+'/tdr_train_theta.npy')
    ec=np.load(O+'/ec_optimal.npy')                                 # (4, cell, 2) MCMC map, as the pipeline produced it
    TR=[]
    for e in tp.EP:
        xy=np.load(f'{GT}em_epoch{e}_xy.npy'); nn=np.array([np.hypot(xy[:,0]-a,xy[:,1]-b).argmin() for a,b in zip(ref['x'],ref['y'])]); TR.append(np.load(f'{GT}em_epoch{e}_ec_true.npy')[nn])
    TR=np.array(TR)
    # station prior from the MAP's own layer-1 EC and the TDR
    cs=sorted(set(pos)); rec=[]
    for c in cs:
        K1=[]
        for t in range(4):
            s=(pos==c)&(tim==t)
            if np.any(s&(lay==0)) and np.any(s&(lay==1)) and np.isfinite(ec[t,c,1]): K1.append(ec[t,c,1]*A/max(th[s&(lay==1)][0],0.03)**M)
        if not K1: continue
        Kc=np.median(K1)
        for t in range(4):
            s=(pos==c)&(tim==t)
            if np.any(s&(lay==0)) and np.isfinite(ec[t,c,1]): rec.append((c,t,ec[t,c,1],max(th[s&(lay==0)][0],0.03)**M*Kc/A))
    rec=np.array(rec); X=np.log(rec[:,2]); Y=np.log(np.clip(rec[:,3],0.01,300)); b=np.polyfit(X,Y,1)
    ec0n=np.exp(np.polyval(b,np.log(np.clip(ec[...,1],0.01,300)))); ec0n=np.clip(ec0n,0.01,300); ec1n=np.clip(ec[...,1]+W0W1*(ec[...,0]-ec0n),0.01,300)
    ok=np.isfinite(ec).all(axis=-1)&np.isfinite(TR).all(axis=-1)
    isst=np.isin(np.arange(ec.shape[1]),cs)[None,:]&ok
    def r(a,T,m): e=(a-T)[m]; return np.sqrt((e**2).mean()),e.mean()
    res=dict(slope=b[0],cells=int(ok.sum()))
    for nm,m in (('all cells',ok),('non-station cells',ok&~isst)):
        res[nm]=dict(l0_before=r(ec[...,0],TR[...,0],m),l0_after=r(ec0n,TR[...,0],m),l1_before=r(ec[...,1],TR[...,1],m),l1_after=r(ec1n,TR[...,1],m))
    out[n]=dict(res=res,ec=ec,ec0n=ec0n,ec1n=ec1n,TR=TR,ok=ok,x=ref['x'],y=ref['y'])
    print(f"=== {n}: regression ln EC0 = {b[1]:+.2f} + {b[0]:.2f} ln EC1 (fit on {len(cs)} stations)")
    for nm in ('all cells','non-station cells'):
        q=res[nm]; print(f"   {nm:18s} layer0 RMSE {q['l0_before'][0]:6.2f} -> {q['l0_after'][0]:6.2f}  bias {q['l0_before'][1]:+6.2f} -> {q['l0_after'][1]:+6.2f} | layer1 RMSE {q['l1_before'][0]:5.2f} -> {q['l1_after'][0]:5.2f}")
pickle.dump(out,open('/tmp/t2map.pkl','wb'))

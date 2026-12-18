import glob, pickle, numpy as np
EP=['1_2020-08-04','4_2021-02-05','6_2021-08-05','7_2021-12-16']; rng=np.random.default_rng(0)
CFG={'L':dict(gt='/tmp/exp3/L/d0p225_wslens/ground_truth/',g='/tmp/mc/runs/0002*map',cv='/tmp/mc/runs/0004*map',c25='/tmp/mc/runs/0006*map',desc='first lens (4 stations)',cvc=80,c25c=20),
     'A':dict(gt='/tmp/exp3/A/rampA/ground_truth/',g='/tmp/exp2/A/runs/0003*map',cv='/tmp/exp2/A/runs/0003*map',c25='/tmp/exp2/A/runs/0004*map',desc='A ramp, sigma_s only',cvc=80,c25c=25),
     'B':dict(gt='/tmp/exp3/B/rampB/ground_truth/',g='/tmp/exp2/B/runs/0003*map',cv='/tmp/exp2/B/runs/0003*map',c25='/tmp/exp2/B/runs/0004*map',desc='B ramp, sigma_s + sigma_w',cvc=50,c25c=25),
     'C':dict(gt='/tmp/exp3/C/lensC/ground_truth/',g='/tmp/exp2/C/runs/0003*map',cv='/tmp/exp2/C/runs/0003*map',c25='/tmp/exp2/C/runs/0004*map',desc='C broad lens',cvc=120,c25c=25)}
out={}
for n,c in CFG.items():
    Og,Ocv,O25=[glob.glob(c[k])[0]+'/output_model' for k in ('g','cv','c25')]
    ref=np.load(Og+'/reference_grid.npz'); x,y=ref['x'],ref['y']
    EC_T,EC_D,TH_N,TH_D,SS,SW=[],[],[],[],[],[]
    for e in EP:
        xy=np.load(f"{c['gt']}em_epoch{e}_xy.npy"); nn=np.array([np.hypot(xy[:,0]-a,xy[:,1]-b).argmin() for a,b in zip(x,y)])
        EC_T.append(np.load(f"{c['gt']}em_epoch{e}_ec_true.npy")[nn]); EC_D.append(np.load(f"{c['gt']}em_epoch{e}_ec_det.npy")[nn])
        TH_N.append(np.load(f"{c['gt']}em_epoch{e}_theta_noisy.npy")[nn]); TH_D.append(np.load(f"{c['gt']}em_epoch{e}_theta.npy")[nn])
        SS.append(np.load(f"{c['gt']}em_epoch{e}_ws_sigma_s.npy")[nn]); SW.append(np.load(f"{c['gt']}em_epoch{e}_ws_sigma_w.npy")[nn])
    EC_T,EC_D,TH_N,TH_D=map(np.array,(EC_T,EC_D,TH_N,TH_D)); tsum=(np.array(SS)+np.array(SW))[0]; feat=np.broadcast_to((tsum>1.1*tsum.min(axis=0))[None],TH_N.shape)
    ec=np.load(Og+'/ec_optimal.npy'); ps=np.load(Og+'/mcmc_conductivity_pstd.npy')[0]
    ok=np.isfinite(ec)&np.isfinite(EC_T)&np.isfinite(ps)
    res=dict(desc=c['desc'])
    # EC of the map
    for nm,T in (('det',EC_D),('true',EC_T)):
        e=(ec-T); res['ec_'+nm]=[float(np.sqrt(np.nanmean(np.where(ok[...,L],e[...,L]**2,np.nan)))) for L in (0,1)]; res['ecb_'+nm]=[float(np.nanmean(np.where(ok[...,L],e[...,L],np.nan))) for L in (0,1)]
    e=ec-EC_T; res['ecp_cov']=[float(np.mean(np.abs(e[...,L][ok[...,L]])<2*ps[...,L][ok[...,L]])) for L in (0,1)]
    # theta: global vs localized, target noisy and det
    th={'global':np.load(Ocv+'/theta_calc_global.npy') if n!='L' else np.load(Og+'/theta_calc.npy'),'cv':np.load(Ocv+'/theta_calc.npy'),'c25':np.load(O25+'/theta_calc.npy')}
    okt=np.isfinite(TH_N)
    for k in th: okt=okt&np.isfinite(th[k])
    def rm(a,T,m): return float(np.sqrt(np.nanmean(np.where(m,(a-T)**2,np.nan))))
    for tgt,T in (('det',TH_D),('noisy',TH_N)):
        for k in th: res[f'th_{k}_{tgt}']=(rm(th[k],T,okt),rm(th[k],T,okt&feat))
    # paired bootstrap on cells, noisy target, feature cells
    ncell=len(x)
    for k in ('cv','c25'):
        d=[]
        for _ in range(500):
            ci=rng.integers(0,ncell,ncell); m=(okt&feat)[:,ci]
            if m.sum()==0: continue
            a=((th[k]-TH_N)**2)[:,ci][m]; b=((th['global']-TH_N)**2)[:,ci][m]; d.append(np.sqrt(a.mean())-np.sqrt(b.mean()))
        res[f'd_{k}']=(res[f'th_{k}_noisy'][1]-res['th_global_noisy'][1],*np.percentile(d,[2.5,97.5]))
    out[n]=res
    print(f"\n=== {n}: {c['desc']}")
    print(f"  map EC (MCMC) RMSE per layer vs det {np.round(res['ec_det'],2)}  vs ec_true {np.round(res['ec_true'],2)};  bias vs ec_true {np.round(res['ecb_true'],2)};  pstd +/-2 coverage vs ec_true {np.round(res['ecp_cov'],2)}")
    for k,lab in (('global','global'),('cv',f"localized CV c={c['cvc']}"),('c25',f"localized c={c['c25c']}")):
        print(f"  theta RMSE {lab:22s} vs det target {res[f'th_{k}_det'][0]:.4f} (feature {res[f'th_{k}_det'][1]:.4f})   vs NOISY target {res[f'th_{k}_noisy'][0]:.4f} (feature {res[f'th_{k}_noisy'][1]:.4f})")
    for k in ('cv','c25'): print(f"  change vs global in feature cells (noisy target) {k}: {res['d_'+k][0]:+.4f} [{res['d_'+k][1]:+.4f},{res['d_'+k][2]:+.4f}]")
pickle.dump(out,open('/tmp/rescore2.pkl','wb'))

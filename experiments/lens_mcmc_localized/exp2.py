import glob, numpy as np, pickle
EP=['1_2020-08-04','4_2021-02-05','6_2021-08-05','7_2021-12-16']
M={'A':('rampA','ramp: sigma_s only (sum +/-9 %)'),'B':('rampB','ramp: sigma_s + sigma_w (sum x2)'),'C':('lensC','broad lens, 14 stations in it (sum +47 %)')}
rng=np.random.default_rng(0); out={}
for n,(tag,desc) in M.items():
    G=f'/tmp/exp2/gen{n}/{tag}/ground_truth/'
    O3=glob.glob(f'/tmp/exp2/{n}/runs/0003*map')[0]+'/output_model'; O4=glob.glob(f'/tmp/exp2/{n}/runs/0004*map')[0]+'/output_model'
    ref=np.load(O3+'/reference_grid.npz'); x,y=ref['x'],ref['y']
    TT=[];SS=[];SW=[]
    for e in EP:
        xy=np.load(f'{G}em_epoch{e}_xy.npy'); nn=np.array([np.hypot(xy[:,0]-a,xy[:,1]-b).argmin() for a,b in zip(x,y)])
        TT.append(np.load(f'{G}em_epoch{e}_theta.npy')[nn]); SS.append(np.load(f'{G}em_epoch{e}_ws_sigma_s.npy')[nn]); SW.append(np.load(f'{G}em_epoch{e}_ws_sigma_w.npy')[nn])
    TT,SS,SW=np.array(TT),np.array(SS),np.array(SW); tsum=(SS+SW)[0]                 # (cell, layer), static
    feat=tsum>1.1*tsum.min(axis=0)                                                    # (cell, layer)
    th={'global':np.load(O3+'/theta_calc_global.npy'),'localized (CV pick)':np.load(O3+'/theta_calc.npy'),'localized c=25':np.load(O4+'/theta_calc.npy')}
    bw=float(np.ravel(np.load(O3+'/ws_localized_bandwidth.npy'))[0])
    wl={'localized (CV pick)':np.load(O3+'/ws_localized_params.npy'),'localized c=25':np.load(O4+'/ws_localized_params.npy')}
    ok=np.isfinite(TT)
    for k in th: ok=ok&np.isfinite(th[k])
    e2={k:np.where(ok,(th[k]-TT)**2,np.nan) for k in th}
    F=np.broadcast_to(feat[None],TT.shape)
    def rmse(e,m): return float(np.sqrt(np.nanmean(np.where(m,e,np.nan))))
    res={'bw':bw,'desc':desc,'n_feat':int((F&ok).sum()),'n_out':int((~F&ok).sum()),'rows':{}}
    ncell=len(x)
    for k in th:
        row={'all':rmse(e2[k],ok),'feat':rmse(e2[k],ok&F),'out':rmse(e2[k],ok&~F)}
        if k!='global':
            d=e2[k]-e2['global']; bs={'all':[], 'feat':[], 'out':[]}
            for _ in range(500):
                c=rng.integers(0,ncell,ncell)
                for nm,m in (('all',ok),('feat',ok&F),('out',ok&~F)):
                    a=e2[k][:,c][m[:,c]]; b=e2['global'][:,c][m[:,c]]
                    bs[nm].append(np.sqrt(np.mean(a))-np.sqrt(np.mean(b)))
            for nm in bs: row['d_'+nm]=(rmse(e2[k],{'all':ok,'feat':ok&F,'out':ok&~F}[nm])-rmse(e2['global'],{'all':ok,'feat':ok&F,'out':ok&~F}[nm]),*np.percentile(bs[nm],[2.5,97.5]))
            s=wl[k][2]+wl[k][3]; res.setdefault('corr',{})[k]=[float(np.corrcoef(s[L][np.isfinite(s[L])],tsum[np.isfinite(s[L]),L])[0,1]) for L in (0,1)]
            res.setdefault('range',{})[k]=[(float(np.nanmin(s[L])),float(np.nanmax(s[L]))) for L in (0,1)]
        res['rows'][k]=row
    res['truth_range']=[(float(tsum[:,L].min()),float(tsum[:,L].max())) for L in (0,1)]
    out[n]=dict(res=res,x=x,y=y,tsum=tsum,th=th,TT=TT,wl=wl,ok=ok)
    print(f"\n=== {n}: {desc}   CV-picked bandwidth {bw:g} m   cells in feature {res['n_feat']} / outside {res['n_out']} (cell-epoch-layer values)")
    for k,r in res['rows'].items():
        line=f"  {k:20s} RMSE all {r['all']:.4f}  feature {r['feat']:.4f}  outside {r['out']:.4f}"
        if k!='global': line+="   | change vs global (95 pct CI): all %+.4f [%+.4f,%+.4f]  feature %+.4f [%+.4f,%+.4f]"%(*r['d_all'],*r['d_feat'])
        print(line)
    for k in res.get('corr',{}): print(f"  fitted sum vs truth sum, {k}: r layer0 {res['corr'][k][0]:+.2f} layer1 {res['corr'][k][1]:+.2f};  fitted range L1 {res['range'][k][1][0]:.0f}-{res['range'][k][1][1]:.0f}  (truth {res['truth_range'][1][0]:.0f}-{res['truth_range'][1][1]:.0f})")
pickle.dump(out,open('/tmp/exp2/out.pkl','wb'))

import glob, numpy as np
EP=['1_2020-08-04','4_2021-02-05','6_2021-08-05','7_2021-12-16']; rng=np.random.default_rng(0)
PRED={'E':('USE LOCALIZED',3.9),'F':('USE LOCALIZED',6.0),'G':('USE GLOBAL',0.0)}; TAG={'E':'lensE','F':'rampF','G':'rampG'}
for n in 'EFG':
    O=glob.glob(f'/tmp/exp4/{n}/runs/*map')[0]+'/output_model'; GT=f'/tmp/exp4/gen{n}/{TAG[n]}/ground_truth/'
    ref=np.load(O+'/reference_grid.npz'); x,y=ref['x'],ref['y']; TD=[]; TN=[]
    for e in EP:
        xy=np.load(f'{GT}em_epoch{e}_xy.npy'); nn=np.array([np.hypot(xy[:,0]-a,xy[:,1]-b).argmin() for a,b in zip(x,y)]); TD.append(np.load(f'{GT}em_epoch{e}_theta.npy')[nn]); TN.append(np.load(f'{GT}em_epoch{e}_theta_noisy.npy')[nn])
    TD,TN=np.array(TD),np.array(TN); tl=np.load(O+'/theta_calc.npy'); tg=np.load(O+'/theta_calc_global.npy'); bw=float(np.ravel(np.load(O+'/ws_localized_bandwidth.npy'))[0])
    ok=np.isfinite(TD)&np.isfinite(tl)&np.isfinite(tg)
    def d(T):
        v=[]
        for _ in range(500):
            ci=rng.integers(0,len(x),len(x)); m=ok[:,ci]; v.append(np.sqrt(((tl-T)**2)[:,ci][m].mean())-np.sqrt(((tg-T)**2)[:,ci][m].mean()))
        r=lambda a: float(np.sqrt(np.mean(((a-T)**2)[ok]))); return r(tl),r(tg),r(tl)-r(tg),*np.percentile(v,[2.5,97.5])
    a=d(TD); b=d(TN); helped=a[4]<0
    verdict='localized clearly better' if a[4]<0 else ('no clear difference' if a[3]<=0<=a[4] or abs(a[2])<0.0005 else 'localized WORSE')
    print(f"{n}: rule predicted {PRED[n][0]} (gain {PRED[n][1]} %), localized c={bw:g}: theta RMSE {a[0]:.4f} vs global {a[1]:.4f}, change {a[2]:+.4f} [{a[3]:+.4f},{a[4]:+.4f}] -> {verdict}   (vs noisy theta {b[2]:+.4f} [{b[3]:+.4f},{b[4]:+.4f}])")

import glob, sys, types, numpy as np
import analyse as an
G='/tmp/mirror2/d0p225_wslens/ground_truth/'; an.G=G
R={'global':'0002','c=80 m':'0004','c=20 m':'0006'}
D={}
for k,n in R.items():
    O=glob.glob(f'/tmp/mc/runs/{n}*map')[0]+'/output_model'
    D[k]=dict(th=np.load(O+'/theta_calc.npy'), wl=np.load(O+'/ws_localized_params.npy') if glob.glob(O+'/ws_localized_params.npy') else None,
              fb=np.load(O+'/ws_localized_fallback.npy') if glob.glob(O+'/ws_localized_fallback.npy') else None)
ref=np.load(glob.glob('/tmp/mc/runs/0002*map')[0]+'/output_model/reference_grid.npz'); x,y=ref['x'],ref['y']
for k in D: print(k, 'theta',D[k]['th'].shape, 'wl', None if D[k]['wl'] is None else D[k]['wl'].shape, 'fb', None if D[k]['fb'] is None else D[k]['fb'].shape)
TT=[];SS=[]
for t,e in enumerate(an.EPOCHS):
    xy=np.load(f'{G}em_epoch{e}_xy.npy'); nn=np.array([np.hypot(xy[:,0]-a,xy[:,1]-b).argmin() for a,b in zip(x,y)])
    TT.append(np.load(f'{G}em_epoch{e}_theta.npy')[nn]); SS.append(np.load(f'{G}em_epoch{e}_ws_sigma_s.npy')[nn])
TT=np.array(TT); SS=np.array(SS); np.save('/tmp/TT.npy',TT); np.save('/tmp/SS.npy',SS)
lens=(SS>120)                                  # (t, cell, layer)
print('lens cells (t,L) counts', lens.sum(axis=(0,1)))
for k,d in D.items():
    th=d['th']; ok=np.isfinite(th)&np.isfinite(TT); err=th-TT
    out=[f'{k:7s}']
    for L in (0,1):
        a=ok[...,L]; out.append(f"L{L} all RMSE {np.sqrt(np.mean(err[...,L][a]**2)):.4f}")
    a=ok[...,1]&lens[...,1]; b=ok[...,1]&~lens[...,1]
    out.append(f"L1 lens RMSE {np.sqrt(np.mean(err[...,1][a]**2)):.4f} bias {err[...,1][a].mean():+.4f} (n={a.sum()}) | L1 outside RMSE {np.sqrt(np.mean(err[...,1][b]**2)):.4f} bias {err[...,1][b].mean():+.4f}")
    print('  '.join(out))

print('\n--- sigma_s recovery (layer 1), localized parameters (order a, m, sigma_w, sigma_s)')
S1=SS[0,:,1]; lensc=S1>120
for k in ('c=80 m','c=20 m'):
    wl=D[k]['wl']; fb=D[k]['fb']
    est=wl[3,1,:]; fall=fb[1,:].astype(bool) if fb is not None else np.zeros(len(est),bool)
    v=np.isfinite(est)&~fall
    r=np.corrcoef(est[v],S1[v])[0,1]
    print(f"{k:7s} cells with a localized fit {v.sum()}/{len(est)}  r(est, truth sigma_s)={r:+.2f}  mean est: lens {np.nanmean(est[v&lensc]):6.1f} outside {np.nanmean(est[v&~lensc]):6.1f}  (truth {S1[lensc].mean():.1f} / {S1[~lensc].mean():.1f})  est range {np.nanmin(est[v]):.0f}-{np.nanmax(est[v]):.0f}")
    print(f"        a {np.nanmean(wl[0,1,v]):.2f}  m {np.nanmean(wl[1,1,v]):.2f}  sigma_w {np.nanmean(wl[2,1,v]):.0f} (truth 500)")

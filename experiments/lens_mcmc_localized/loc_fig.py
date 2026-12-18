import glob, sys, types, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'/home/claude/mfc2_EA-EM_TDR'); import generate_synthetic_real_mirror as g
plt.rcParams.update({'font.size': 8.5})
TT=np.load('/tmp/TT.npy'); SS=np.load('/tmp/SS.npy')
R={'global':'0002','localized c = 80 m':'0004','localized c = 20 m':'0006'}
D={k:{'th':np.load(glob.glob(f'/tmp/mc/runs/{n}*map')[0]+'/output_model/theta_calc.npy'),
      'wl':(np.load(glob.glob(f'/tmp/mc/runs/{n}*map')[0]+'/output_model/ws_localized_params.npy') if k!='global' else None)} for k,n in R.items()}
ref=np.load(glob.glob('/tmp/mc/runs/0002*map')[0]+'/output_model/reference_grid.npz'); x=ref['x']-ref['x'].min(); y=ref['y']-ref['y'].min()
cx=g._X0+g.LENS_CENTER_FRAC[0]*(g._X1-g._X0)-ref['x'].min(); cy=g._Y0+g.LENS_CENTER_FRAC[1]*(g._Y1-g._Y0)-ref['y'].min()
t,L=1,1
def sc(a,v,title,cmap,vmin,vmax,lab):
    ok=np.isfinite(v); m=a.scatter(x[ok],y[ok],c=v[ok],s=70,marker='s',cmap=cmap,vmin=vmin,vmax=vmax)
    a.plot(cx,cy,'k+',ms=12,mew=1.5); a.set_title(title,fontsize=9); a.set_aspect('equal'); a.set_xlabel('x [m]'); a.set_ylabel('y [m]'); plt.colorbar(m,ax=a,shrink=.8,label=lab)
fig,ax=plt.subplots(2,3,figsize=(13,8))
sc(ax[0,0],SS[0,:,L],'(a) TRUTH sigma_s, layer 1','YlOrBr',90,250,'mS/m')
for j,k in enumerate(('localized c = 80 m','localized c = 20 m')):
    est=D[k]['wl'][3,L,:]; r=np.corrcoef(est,SS[0,:,L])[0,1]
    sc(ax[0,j+1],est,f'({"bc"[j]}) fitted sigma_s, {k}  (r with truth = {r:+.2f})','YlOrBr',90,250,'mS/m')
for j,k in enumerate(R):
    th=D[k]['th'][t,:,L]; e=th-TT[t,:,L]; ok=np.isfinite(e); rm=np.sqrt(np.mean(e[ok]**2))
    sc(ax[1,j],e,f'({"def"[j]}) theta error, {k}  (RMSE {rm:.4f})','RdBu_r',-0.06,0.06,'m3/m3')
fig.suptitle('Lens mirror, MCMC, epoch 2 (Feb-21), layer 1: does the localized calibration recover the lens? + = lens centre',fontsize=10)
fig.tight_layout(rect=[0,0,1,.96]); fig.savefig('/mnt/user-data/outputs/fig5_lens_localized.png',dpi=140)

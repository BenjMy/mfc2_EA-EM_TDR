import pickle, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8.5,'axes.spines.top':False,'axes.spines.right':False})
LOO=pickle.load(open('/tmp/t2loo.pkl','rb')); MAP=pickle.load(open('/tmp/t2map.pkl','rb')); TH=pickle.load(open('/tmp/t2theta.pkl','rb'))
mir=list('LABC'); lab={'L':'L\nfirst lens','A':'A\nramp, sigma_s','B':'B\nramp, sigma_s+w','C':'C\nbroad lens'}; x=np.arange(4)
fig,ax=plt.subplots(2,3,figsize=(15,9))
a=ax[0,0]
for j,(nm,col) in enumerate((('unconstrained inversion','#999999'),('TDR prior at the stations','#27ae60'),('LOSO: EC0 = f(EC1)','#2c7fb8'))):
    a.bar(x+(j-1)*.26,[LOO[m][j] for m in mir],.25,color=col,label=nm)
a.set_xticks(x); a.set_xticklabels([lab[m] for m in mir],fontsize=7.5); a.set_ylabel('layer-0 EC RMSE vs ec_true [mS/m]'); a.legend(fontsize=7.5); a.set_title('(a) at the stations (~76 station-epochs)')
a=ax[0,1]
for j,(k,col,nm) in enumerate((('l0_before','#e67e22','layer 0, before'),('l0_after','#e67e22','layer 0, after'),('l1_before','#2c7fb8','layer 1, before'),('l1_after','#2c7fb8','layer 1, after'))):
    a.bar(x+(j-1.5)*.2,[MAP[m]['res']['all cells'][k][0] for m in mir],.19,color=col,alpha=.45 if 'before' in k else 1,label=nm)
a.set_xticks(x); a.set_xticklabels([lab[m] for m in mir],fontsize=7.5); a.set_ylabel('map EC RMSE vs ec_true [mS/m]'); a.legend(fontsize=7.5); a.set_title('(b) whole MCMC maps (359 cells x 4 epochs): layer 0 halves')
a=ax[0,2]
for j,(k,col,nm) in enumerate((('pipe','#999999','pipeline theta_calc'),(None,'#bbbbbb','simple global WS, original EC'),(None,'#27ae60','simple global WS, refined EC'))):
    v=[TH[m]['pipe'][0] if j==0 else TH[m]['res']['original EC' if j==1 else 'refined EC'][0] for m in mir]; a.bar(x+(j-1)*.26,v,.25,color=col,label=nm)
a.set_xticks(x); a.set_xticklabels([lab[m] for m in mir],fontsize=7.5); a.set_ylabel('layer-0 theta RMSE vs truth [m3/m3]'); a.legend(fontsize=7.5); a.set_title('(c) water content of layer 0: -29 to -38 % on L, A, C; -8 % on B')
t=1
for q,(key,ttl) in enumerate((('ec','(d) layer-0 EC error, original (mirror B, epoch 2)'),('ec0n','(e) layer-0 EC error, refined'))):
    a=ax[1,q]; d=pickle.load(open('/tmp/t2map.pkl','rb'))['B']; e=(d[key][t]-d['TR'][t][:,0]) if key=='ec0n' else (d['ec'][t][:,0]-d['TR'][t][:,0])
    ok=np.isfinite(e); m=a.scatter(d['x'][ok]-d['x'].min(),d['y'][ok]-d['y'].min(),c=e[ok],s=42,marker='s',cmap='RdBu_r',vmin=-30,vmax=30); a.set_aspect('equal'); a.set_title(f'{ttl}\nRMSE {np.sqrt(np.mean(e[ok]**2)):.1f} mS/m'); plt.colorbar(m,ax=a,shrink=.75,label='mS/m')
a=ax[1,2]; d=pickle.load(open('/tmp/t2map.pkl','rb'))['C']; ok=d['ok']
a.scatter(d['TR'][...,0][ok],d['ec'][...,0][ok],s=5,alpha=.35,color='#e67e22',label='original'); a.scatter(d['TR'][...,0][ok],d['ec0n'][ok],s=5,alpha=.35,color='#27ae60',label='refined')
lim=[0,130]; a.plot(lim,lim,'k--',lw=.8); a.set_xlabel('true EC of layer 0 [mS/m]'); a.set_ylabel('map EC of layer 0 [mS/m]'); a.legend(fontsize=8,markerscale=3); a.set_title('(f) mirror C, all cells: the +12 mS/m bias disappears')
fig.suptitle('T2: constraining the top-layer EC with the TDR (Waxman-Smits link, K from layer 1, relation EC0 = f(EC1) learned at the stations)',fontsize=10.5)
fig.tight_layout(rect=[0,0,1,.96]); fig.savefig('/mnt/user-data/outputs/fig10_layer0_tdr_prior.png',dpi=135); print('ok')

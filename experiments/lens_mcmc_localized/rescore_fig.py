import pickle, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8.5,'axes.spines.top':False,'axes.spines.right':False})
P1=pickle.load(open('/tmp/rescore1.pkl','rb')); R=P1['rows']; P2=pickle.load(open('/tmp/rescore2.pkl','rb'))
col={'L-BFGS-B':'#555555','ROPE':'#e67e22','DREAM':'#2c7fb8','MCMC':'#27ae60','SCEUA':'#c0392b'}
keys=[('L-BFGS-B',100),('MCMC',500),('MCMC',5000),('DREAM',3000),('ROPE',3000),('SCEUA',5000)]
fig,ax=plt.subplots(2,2,figsize=(13,9)); x=np.arange(len(keys)); lab=[f"{k[0]}\n{k[1]}" for k in keys]
a=ax[0,0]
a.bar(x-.2,[R[k]['rmse_det'] for k in keys],.38,color='#bbbbbb',label='vs deterministic truth (old scoring)'); a.bar(x+.2,[R[k]['rmse_true'] for k in keys],.38,color=[col[k[0]] for k in keys],label='vs ec_true (EC that generated the data)')
a.axhline(5.2,color='k',ls='--',lw=.8); a.text(len(keys)-.5,5.5,'irreducible floor of the old target: 5.2',ha='right',fontsize=7)
a.set_xticks(x); a.set_xticklabels(lab); a.set_ylabel('EC RMSE [mS/m], 80 points'); a.legend(fontsize=7.5,loc='upper left'); a.set_title('(a) the right target lowers every RMSE by only ~0.9 mS/m')
a=ax[0,1]
a.bar(x-.2,[R[k]['rl'][0] for k in keys],.38,color='#e67e22',label='layer 0'); a.bar(x+.2,[R[k]['rl'][1] for k in keys],.38,color='#2c7fb8',label='layer 1')
a.set_xticks(x); a.set_xticklabels(lab); a.set_ylabel('RMSE vs ec_true [mS/m]'); a.legend(fontsize=8); a.set_title('(b) the whole error is layer 0 (13.7 mS/m, bias +9.7); layer 1 is 1.9')
a=ax[1,0]; mir=['L','A','B','C']; xx=np.arange(4)
for j,(L,nm,cc) in enumerate(((0,'layer 0','#e67e22'),(1,'layer 1','#2c7fb8'))):
    a.bar(xx+(j*2-1.5)*.2,[P2[m]['ec_det'][L] for m in mir],.19,color=cc,alpha=.4,label=f'{nm}, vs deterministic')
    a.bar(xx+(j*2-.5)*.2,[P2[m]['ec_true'][L] for m in mir],.19,color=cc,label=f'{nm}, vs ec_true')
a.set_xticks(xx); a.set_xticklabels([f"{m}: {P2[m]['desc']}" for m in mir],fontsize=7); a.set_ylabel('MCMC map EC RMSE [mS/m]'); a.legend(fontsize=7,ncol=2); a.set_title('(c) maps of the 4 mirrors: layer 1 error halves with the right target (5.1 -> 2.3)')
a=ax[1,1]
for i,m in enumerate(mir):
    for q,(k,mk) in enumerate((('d_cv','o'),('d_c25','s'))):
        v,lo,hi=P2[m][k]; a.errorbar(i+(q-.5)*.2,v,yerr=[[v-lo],[hi-v]],fmt=mk,capsize=3,color=['#7f7f7f','#e67e22','#2c7fb8','#27ae60'][i])
a.axhline(0,color='k',lw=.8); a.set_xticks(range(4)); a.set_xticklabels([f"{m}" for m in mir]); a.set_ylabel('change in theta RMSE vs global, feature cells [m3/m3]')
a.set_title('(d) localization vs global scored against the NOISY theta: same conclusions\n(circle = CV-picked c, square = fixed c; B only: -0.011 [-0.014,-0.009])',fontsize=9)
fig.suptitle('Re-scoring against the EC / theta that actually generated the data (ec_true, theta_noisy)',fontsize=10.5)
fig.tight_layout(rect=[0,0,1,.96]); fig.savefig('/mnt/user-data/outputs/fig9_rescoring_ec_true.png',dpi=140)

import pickle, glob, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False})
R={}
for f in glob.glob('/tmp/samp_*.pkl'):
    r=pickle.load(open(f,'rb')); R[(r['method'],r['rep'])]=r
col={'L-BFGS-B':'#555555','ROPE':'#e67e22','DREAM':'#2c7fb8','MCMC':'#27ae60','SCEUA':'#c0392b'}
fig,ax=plt.subplots(2,2,figsize=(11.5,8))
a=ax[0,0]
for (m,rp),r in sorted(R.items()):
    a.scatter(r['time']*1000,r['rmse'],s=45,color=col[m]); a.annotate(f"{m} {rp}",(r['time']*1000,r['rmse']),fontsize=6.5,xytext=(4,3),textcoords='offset points')
a.set_xscale('log'); a.set_xlabel('cost [ms per point, 1 core]'); a.set_ylabel('RMSE vs true EC [mS/m]'); a.set_title('(a) accuracy vs cost: all but SCEUA share the same error')
a=ax[0,1]
keys=[k for k in sorted(R) if 'cov' in R[k]]
cov=[R[k]['cov']*100 for k in keys]; a.bar(range(len(keys)),cov,color=[col[k[0]] for k in keys]); a.axhline(95,color='k',ls='--'); a.text(-.45,98,'nominal 95 %',ha='left',fontsize=7)
a.set_xticks(range(len(keys))); a.set_xticklabels([f"{k[0]}\n{k[1]}" for k in keys],fontsize=6.5); a.set_ylim(0,105); a.set_ylabel('% of values with |err| < 2 pstd')
a.set_title('(b) does the returned pstd cover the true error?')
for i,k in enumerate(keys): a.text(i,R[k]['cov']*100+1.5,f"rho={R[k]['rho']:.2f}",ha='center',fontsize=6.3)
a=ax[1,0]
for k,c in ((('ROPE',3000),'#e67e22'),(('DREAM',3000),'#2c7fb8'),(('MCMC',5000),'#27ae60')):
    r=R[k]; a.scatter(r['PS'].ravel(),np.abs(r['err']).ravel(),s=9,alpha=.5,color=c,label=f"{k[0]} {k[1]}  (rho={r['rho']:.2f})")
xx=np.logspace(-2,2.3,10); a.plot(xx,2*xx,'k--',lw=.8,label='|err| = 2 pstd'); a.set_xscale('log'); a.set_yscale('log')
a.set_xlabel('returned pstd [mS/m]'); a.set_ylabel('|error| vs truth [mS/m]'); a.legend(fontsize=7); a.set_title('(c) MCMC/DREAM spread tracks the error; ROPE does not')
a=ax[1,1]; w=.2
for j,(L,nm) in enumerate(((0,'layer 0 (0-0.225 m)'),(1,'layer 1 (> 0.225 m)'))):
    for i,k in enumerate([('ROPE',3000),('DREAM',3000),('MCMC',5000)]):
        r=R[k]; a.bar(i+(j-.5)*.38,np.abs(r['err'][:,L]).mean(),.18,color='#999999' if j==0 else '#cccccc',edgecolor='k',lw=.4,label='mean |error|' if (i==0) else None) if False else None
names=[('ROPE',3000),('DREAM',3000),('MCMC',5000)]
for i,k in enumerate(names):
    r=R[k]
    for j in (0,1):
        a.bar(i+(j-.5)*.4+(-.1),np.abs(r['err'][:,j]).mean(),.18,color='#444444',alpha=.9 if j==0 else .5)
        a.bar(i+(j-.5)*.4+(.1),r['PS'][:,j].mean(),.18,color=col[k[0]],alpha=.95 if j==0 else .5)
a.set_xticks(range(3)); a.set_xticklabels([f"{k[0]} {k[1]}" for k in names]); a.set_ylabel('mS/m')
a.set_title('(d) mean |error| (dark) vs mean pstd (colour); solid = layer 0, light = layer 1')
fig.suptitle('emagpy samplers on the lens mirror: 80 points (dry + wet epoch), fixed depths, CS forward model, 2 conductivities per point',fontsize=10)
fig.tight_layout(rect=[0,0,1,.96]); fig.savefig('/mnt/user-data/outputs/fig3_emagpy_samplers.png',dpi=140)

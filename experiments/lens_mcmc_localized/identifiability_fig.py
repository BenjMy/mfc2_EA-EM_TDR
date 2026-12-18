import sys, numpy as np, warnings, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/claude/mfc2_EA-EM_TDR')
import generate_synthetic_real_mirror as g
from emagpy import Problem
from t2 import data, run
plt.rcParams.update({'font.size':8.5,'axes.spines.top':False,'axes.spines.right':False})
freqs=[425,1525,5325,18325,63025,92775]
def fwd(fm,models,n=None):
    models=np.asarray(models,float); n=len(models); k=Problem(); mi=[models]; di=[np.tile([0.225],(n,1))]; k.models=mi; k.depths=di
    return k.forward(forwardModel=fm,coils=g.GEM2_COILS,models=mi,depths=di)[0].values.reshape(n,-1)
f1,T1=data(1,40); f4,T4=data(4,40)
fig,ax=plt.subplots(2,2,figsize=(12,9))
# (a) ECa vs frequency, CS vs Q
a=ax[0,0]; pts=T4[[0,10,20]]
for i,p in enumerate(pts):
    for fm,ls in (('CS','-'),('Q',':')):
        e=fwd(fm,[p])[0]; a.plot(freqs,e/e[0],ls,marker='o',ms=4,color=f'C{i}',label=f'point {i+1}, {fm}' if True else None)
a.set_xscale('log'); a.set_xlabel('frequency [Hz]'); a.set_ylabel('ECa / ECa at 425 Hz'); a.legend(fontsize=7,ncol=2)
a.set_title('(a) CS: all 6 frequencies give the SAME ECa (1 datum per point);\nthe full-Maxwell Q model does depend on frequency',fontsize=9)
# (b) sensitivity of ECa to each layer
a=ax[0,1]
for j,(T,nm) in enumerate(((T1,'dry epoch 1'),(T4,'wet epoch 4'))):
    base=fwd('CS',T)[:,0]; s0=(fwd('CS',T+np.array([10,0]))[:,0]-base)/base*100; s1=(fwd('CS',T+np.array([0,10]))[:,0]-base)/base*100
    a.bar(j*3,s0.mean(),1,color='#e67e22',label='+10 mS/m in layer 0' if j==0 else None); a.bar(j*3+1,s1.mean(),1,color='#2c7fb8',label='+10 mS/m in layer 1' if j==0 else None)
a.set_xticks([.5,3.5]); a.set_xticklabels(['dry epoch 1','wet epoch 4']); a.set_ylabel('change of the (single) ECa [%]'); a.legend(fontsize=8)
a.set_title('(b) layer 0 is about 7x less constrained than layer 1',fontsize=9)
# (c) noise-free inversion vs truth
a=ax[1,0]
for T,f,mk,nm in ((T1,'/tmp/clean_1_0.csv','o','dry epoch 1'),(T4,'/tmp/clean_4_0.csv','s','wet epoch 4')):
    m,_,_=run(f,'L-BFGS-B',100)
    a.scatter(T[:,0],m[:,0],s=18,marker=mk,color='#e67e22',alpha=.8,label=f'layer 0, {nm}'); a.scatter(T[:,1],m[:,1],s=18,marker=mk,color='#2c7fb8',alpha=.8,label=f'layer 1, {nm}')
lim=a.get_xlim(); a.plot([0,100],[0,100],'k--',lw=.8); a.set_xlabel('true EC [mS/m]'); a.set_ylabel('inverted EC [mS/m]'); a.legend(fontsize=7)
a.set_title('(c) NOISE-FREE data, same forward model: inversion still overestimates\nlayer 0 (data are fitted exactly; zero misfit)',fontsize=9)
# (d) misfit valley for one point
a=ax[1,1]; p=T4[0]; obs=fwd('CS',[p])[0,0]
L0,L1=np.meshgrid(np.linspace(1,120,70),np.linspace(1,120,70)); M=np.c_[L0.ravel(),L1.ravel()]
E=fwd('CS',M)[:,0].reshape(L0.shape); mis=np.abs(E-obs)/obs*100
cs=a.contourf(L0,L1,np.clip(mis,0,30),levels=[0,1,3,5,10,20,30],cmap='viridis_r'); plt.colorbar(cs,ax=a,label='ECa misfit [%] (3 % = the data noise)')
a.plot(*p,'r*',ms=14,label='truth'); a.contour(L0,L1,mis,levels=[3],colors='w',linewidths=1.2)
a.set_xlabel('layer 0 EC [mS/m]'); a.set_ylabel('layer 1 EC [mS/m]'); a.legend(fontsize=8)
a.set_title('(d) one point (wet epoch): every pair on the valley fits the datum;\nwhite line = 3 % misfit contour',fontsize=9)
fig.suptitle('Why the EC of layer 0 is biased: with the CS forward model the 6-frequency data are one datum per point for two unknowns',fontsize=10)
fig.tight_layout(rect=[0,0,1,.96]); fig.savefig('/mnt/user-data/outputs/fig8_identifiability_diagnosis.png',dpi=140)
print('ok')

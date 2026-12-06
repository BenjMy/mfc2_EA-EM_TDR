import numpy as np, sys
import t2_prior as tp
A,M=tp.A,tp.M
tp.ready_csv('/tmp/exp3/L/d0p225_wslens/EMI_MFC2_synthetic/1_ALENTO_040820.csv','/tmp/ready_0.csv'); w0,w1=tp.cs_weights()
res={}
for n in 'LABC':
    ref,pos,tim,lay,th,D=tp.load(n); rows=[]
    for c in sorted(set(pos)):
        for t in range(4):
            s=(pos==c)&(tim==t)
            if not (np.any(s&(lay==0)) and np.any(s&(lay==1))): continue
            d=D[t]; i=int(np.argmin(np.hypot(d['xy'][:,0]-ref['x'][c],d['xy'][:,1]-ref['y'][c]))); rows.append((c,t,i,float(th[s&(lay==0)][0]),float(th[s&(lay==1)][0])))
    R=np.array(rows); C_=R[:,0].astype(int); T_=R[:,1].astype(int); I_=R[:,2].astype(int); th0,th1=R[:,3],R[:,4]
    eca=np.array([D[t]['eca'][i] for t,i in zip(T_,I_)]); mu=np.array([D[t]['m'][i] for t,i in zip(T_,I_)]); tr=np.array([D[t]['ec_true'][i] for t,i in zip(T_,I_)])
    # K per station from layer 1 (static in time): median over that station's epochs
    K1=mu[:,1]*A/np.clip(th1,0.03,None)**M; Kst={c:np.median(K1[C_==c]) for c in set(C_)}; K=np.array([Kst[c] for c in C_])
    e0p=np.clip(np.clip(th0,0.03,None)**M*K/A,0.01,300.0)                 # TDR-prior EC of layer 0 (station-level)
    # leave-one-station-out regression  ln EC0_prior = a + b ln EC1u
    pred=np.zeros(len(R)); 
    for c in set(C_):
        tr_m=C_!=c; X=np.log(mu[tr_m,1]); Y=np.log(e0p[tr_m]); b=np.polyfit(X,Y,1); pred[C_==c]=np.exp(np.polyval(b,np.log(mu[C_==c,1])))
    def r(nm,v):
        e=v-tr[:,0]; print(f"   {nm:44s} layer0 RMSE {np.sqrt((e**2).mean()):6.2f}  bias {e.mean():+6.2f}"); return np.sqrt((e**2).mean())
    print(f"\n=== {n}: {len(R)} station-epochs, {len(set(C_))} stations")
    a=r('unconstrained inversion',mu[:,0]); b=r('TDR prior at the station (K per station, L1)',e0p); c=r('LOSO regression EC0 = f(EC1) from the prior',pred)
    ec0_est=np.exp(np.polyval(np.polyfit(np.log(mu[:,1]),np.log(e0p),1),np.log(mu[:,1]))); r('regression fitted on all stations (in-sample)',ec0_est)
    # propagated to layer 1 via the exact ECa constraint for the LOSO case
    e1=np.clip((eca-w0*pred)/w1,0.01,300.0); e=e1-tr[:,1]; print(f"   layer 1 after constraint (LOSO EC0): RMSE {np.sqrt((e**2).mean()):.2f} bias {e.mean():+.2f}   [unconstrained layer 1 RMSE {np.sqrt(((mu[:,1]-tr[:,1])**2).mean()):.2f}]")
    res[n]=(a,b,c)
import pickle; pickle.dump(res,open('/tmp/t2loo.pkl','wb'))

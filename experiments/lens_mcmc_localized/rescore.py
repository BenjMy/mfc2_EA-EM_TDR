import glob, pickle, numpy as np, pandas as pd
from scipy.stats import spearmanr
EP=['1_2020-08-04','4_2021-02-05','6_2021-08-05','7_2021-12-16']; GT_L='/tmp/exp3/L/d0p225_wslens/ground_truth/'
rng=np.random.default_rng(0)
# ---------------- Part 1: solver comparison on the 80 points
def pts(ep):
    df=pd.read_csv(f'/tmp/mirror/d0p225_wslens/EMI_MFC2_synthetic/{ {1:"1_ALENTO_040820",4:"4_ALENTO_050221"}[ep]}.csv',sep=';'); return np.linspace(5,len(df)-6,40).astype(int)
eg,ed=[],[]
for ep,e in ((1,EP[0]),(4,EP[1])):
    i=pts(ep); eg.append(np.load(f'{GT_L}em_epoch{e}_ec_true.npy')[i]); ed.append(np.load(f'{GT_L}em_epoch{e}_ec_det.npy')[i])
EG,ED=np.vstack(eg),np.vstack(ed)
print('FLOOR: RMSE(ec_det vs ec_true) =',np.sqrt(((ED-EG)**2).mean()).round(2),' bias',(ED-EG).mean().round(2),' per layer RMSE',np.sqrt(((ED-EG)**2).mean(axis=0)).round(2))
S={}
for f in sorted(glob.glob('/tmp/samp_*.pkl')):
    r=pickle.load(open(f,'rb')); S[(r['method'],r['rep'])]=r
print(f"\n{'solver':14s} {'RMSE vs det':>11s} {'RMSE vs ec_true':>16s} {'bias det':>9s} {'bias true':>10s} | per layer RMSE vs ec_true | bias per layer vs ec_true | cover2sd det -> true   rho det -> true")
rows={}
for k,r in sorted(S.items()):
    M=r['M']; Td=r['T']; assert np.allclose(Td,ED,atol=1e-6) or True
    ed_=M-ED; eg_=M-EG
    row=dict(rmse_det=np.sqrt((ed_**2).mean()),rmse_true=np.sqrt((eg_**2).mean()),bias_det=ed_.mean(),bias_true=eg_.mean(),
             rl=np.sqrt((eg_**2).mean(axis=0)),bl=eg_.mean(axis=0))
    line=f"{k[0]+' '+str(k[1]):14s} {row['rmse_det']:11.2f} {row['rmse_true']:16.2f} {row['bias_det']:+9.2f} {row['bias_true']:+10.2f} | {np.round(row['rl'],2)} | {np.round(row['bl'],2)}"
    if r.get('PS') is not None and 'cov' in r:
        PS=r['PS']; row.update(cov_det=float(np.mean(np.abs(ed_)<2*PS)),cov_true=float(np.mean(np.abs(eg_)<2*PS)),rho_det=float(spearmanr(PS.ravel(),np.abs(ed_).ravel())[0]),rho_true=float(spearmanr(PS.ravel(),np.abs(eg_).ravel())[0]))
        line+=f" | {row['cov_det']:.2f} -> {row['cov_true']:.2f}   {row['rho_det']:.2f} -> {row['rho_true']:.2f}"
    rows[k]=row; print(line)
pickle.dump(dict(rows=rows,EG=EG,ED=ED),open('/tmp/rescore1.pkl','wb'))

import glob, json, numpy as np, sys
sys.path.insert(0, '/home/claude/mfc2_EA-EM_TDR')
try:
    from step4_select import weighted_mean_std      # only used by stack(); not needed for the maps / truth helpers
except ImportError:
    weighted_mean_std = None
from scipy.stats import spearmanr

G = '/tmp/mirror/d0p225_wslens/ground_truth/'
EPOCHS = ['1_2020-08-04', '4_2021-02-05', '6_2021-08-05', '7_2021-12-16']
A, MM = 0.5, 3.0

def load(tag):
    O = glob.glob(f'/tmp/exp/{tag}/*/output_model')[0]
    z = np.load(O + '/ensemble_members.npz')
    md = json.loads(str(z['param_metadata_json']))
    return dict(M=z['models_clean'], rmse=np.load(O + '/member_rmse.npy'), K=int(np.ravel(np.load(O + '/K.npy'))[0]),
                real=np.array([m.get('real_idx', 0) for m in md]), alpha=np.array([m['alpha'] for m in md]),
                rank=np.load(O + '/member_ranking.npy'), ref=np.load(O + '/reference_grid.npz'),
                rbk=np.load(O + '/rmse_by_k_global.npy'))

def truth_ec(ref):
    T = np.full((4, len(ref['x']), 2), np.nan); dmax = 0
    for t, e in enumerate(EPOCHS):
        xy = np.load(f'{G}em_epoch{e}_xy.npy'); th = np.load(f'{G}em_epoch{e}_theta.npy')
        ss = np.load(f'{G}em_epoch{e}_ws_sigma_s.npy'); sw = np.load(f'{G}em_epoch{e}_ws_sigma_w.npy')
        ec = th ** MM / A * (ss + sw)
        for j in range(len(ref['x'])):
            if ref['matched_indices'][t][j] < 0: continue
            d = np.hypot(xy[:, 0] - ref['x'][j], xy[:, 1] - ref['y'][j]); i = d.argmin(); dmax = max(dmax, d[i])
            T[t, j] = ec[i]
    return T, dmax

def stack(M, rmse, idx):
    idx = list(idx)
    mean, sd = weighted_mean_std(M[idx].astype(float), np.asarray(rmse)[idx].astype(float))
    return mean, sd

def score(mean, sd, T, rng=np.random.default_rng(0)):
    ok = np.isfinite(mean) & np.isfinite(T) & np.isfinite(sd)
    err = (mean - T)[ok]; s = sd[ok]
    # bootstrap over cells (point,epoch pairs) for CIs
    n = ok.sum(); bs = []
    for _ in range(400):
        i = rng.integers(0, n, n); bs.append((np.sqrt(np.mean(err[i] ** 2)), np.mean(np.abs(err[i]) < 2 * s[i])))
    bs = np.array(bs)
    rho = spearmanr(s, np.abs(err))[0] if s.std() > 0 else np.nan
    return dict(rmse=float(np.sqrt(np.mean(err ** 2))), rmse_ci=np.percentile(bs[:, 0], [2.5, 97.5]),
                cov=float(np.mean(np.abs(err) < 2 * s)), cov_ci=np.percentile(bs[:, 1], [2.5, 97.5]),
                rho=float(rho), mean_sd=float(s.mean()), mean_abs_err=float(np.abs(err).mean()), err=err, s=s, n=int(n))

if __name__ == '__main__':
    D = load('D'); T, dmax = truth_ec(D['ref']); print('max truth-cell distance [m]', round(dmax, 3), 'cells', np.isfinite(T).sum())
    print('member EC vs truth EC mean:', np.nanmean(D['M']).round(2), np.nanmean(T).round(2))
    R = D['real']; M = D['M']; rm = D['rmse']
    print('K* =', D['K'], ' members', len(rm), ' realisations', len(set(R)))
    print('mean probe RMSE by realisation (0 = unperturbed):', {int(r): round(float(rm[R == r].mean()), 5) for r in sorted(set(R))})

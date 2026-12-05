import glob, sys, types, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import analyse as an
plt.rcParams.update({'font.size': 8.5})
G = '/tmp/mirror2/d0p225_wslens/ground_truth/'; an.G = G
O = glob.glob('/tmp/mc/runs/*map')[-1] + '/output_model'
ref = np.load(O + '/reference_grid.npz'); x, y = ref['x'], ref['y']
ec = np.load(O + '/ec_optimal.npy'); ps = np.load(O + '/mcmc_conductivity_pstd.npy')[0]; th = np.load(O + '/theta_calc.npy')
T, _ = an.truth_ec(ref)
t, L = 1, 1                                   # epoch 2 (Feb-21, wet), layer 1 = where the lens is
e = an.EPOCHS[t]; xy = np.load(f'{G}em_epoch{e}_xy.npy')
nn = np.array([np.hypot(xy[:, 0] - a, xy[:, 1] - b).argmin() for a, b in zip(x, y)])
ss = np.load(f'{G}em_epoch{e}_ws_sigma_s.npy')[nn, L]; thT = np.load(f'{G}em_epoch{e}_theta.npy')[nn, L]
valid = np.isfinite(ec[t, :, L])
def sc(a, v, title, cmap, vmin=None, vmax=None, lab=''):
    m = a.scatter(x[valid] - x.min(), y[valid] - y.min(), c=v[valid], s=75, marker='s', cmap=cmap, vmin=vmin, vmax=vmax)
    a.set_title(title, fontsize=9); a.set_aspect('equal'); a.set_xlabel('x [m]'); a.set_ylabel('y [m]'); plt.colorbar(m, ax=a, shrink=.8, label=lab)
fig, ax = plt.subplots(2, 3, figsize=(13, 8))
sc(ax[0, 0], ss, '(a) TRUTH: sigma_s of the lens (layer 1)', 'YlOrBr', lab='mS/m')
lo, hi = np.nanmin(T[t, :, L]), np.nanmax(T[t, :, L])
sc(ax[0, 1], T[t, :, L], '(b) TRUTH: EC of layer 1', 'viridis', lo, hi, 'mS/m')
sc(ax[0, 2], ec[t, :, L], '(c) MCMC map: EC of layer 1', 'viridis', lo, hi, 'mS/m')
err = ec[t, :, L] - T[t, :, L]; r = np.nanmax(np.abs(err))
sc(ax[1, 0], err, f'(d) error MCMC - truth (RMSE {np.sqrt(np.nanmean(err**2)):.1f} mS/m)', 'RdBu_r', -r, r, 'mS/m')
sc(ax[1, 1], ps[t, :, L], '(e) MCMC posterior std (pstd)', 'magma', lab='mS/m')
z = np.abs(err) / ps[t, :, L]
sc(ax[1, 2], z, f'(f) |error| / pstd  ({np.mean(z[valid] < 2) * 100:.0f} % of cells below 2)', 'coolwarm', 0, 4, '')
# mark the lens centre
import generate_synthetic_real_mirror as g
cx = g._X0 + g.LENS_CENTER_FRAC[0] * (g._X1 - g._X0) - x.min(); cy = g._Y0 + g.LENS_CENTER_FRAC[1] * (g._Y1 - g._Y0) - y.min()
for a in ax.ravel(): a.plot(cx, cy, 'k+', ms=12, mew=1.5)
fig.suptitle('Lens mirror, MCMC map, epoch 2 (Feb-21), layer 1 (> 0.225 m). + = lens centre. Cells shown: %d of 359' % valid.sum(), fontsize=10)
fig.tight_layout(rect=[0, 0, 1, .96]); fig.savefig('/mnt/user-data/outputs/fig4_lens_mcmc_map.png', dpi=140)
# numbers inside / outside the lens
inl = (ss > 1.2 * np.nanmin(ss)) & valid; out = (~inl) & valid
print('cells in lens', inl.sum(), 'outside', out.sum())
for nm, m in (('lens', inl), ('outside', out)):
    if m.sum(): print(f'{nm:8s} truth EC {np.nanmean(T[t,:,L][m]):6.1f}  MCMC EC {np.nanmean(ec[t,:,L][m]):6.1f}  bias {np.nanmean(err[m]):+6.1f}  pstd {np.nanmean(ps[t,:,L][m]):5.1f}')
print('sigma_s range', ss.min(), ss.max())

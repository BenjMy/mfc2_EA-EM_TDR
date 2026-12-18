import pickle, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False})
P = pickle.load(open('/tmp/priorcmp.pkl', 'rb'))
mir = list('LABC')
lab = {'L': 'L\nfirst lens', 'A': 'A\nramp, sigma_s', 'B': 'B\nramp, sigma_s+w', 'C': 'C\nbroad lens'}
meth = [('global', '#bbbbbb', 'global'), ('localized', '#7f7f7f', 'localized (CV pick)'),
        ('global+prior', '#a6dba0', 'global + layer-0 prior'), ('localized+prior', '#1b7837', 'localized + layer-0 prior')]
x = np.arange(4)
fig, ax = plt.subplots(2, 3, figsize=(15, 9))
for q, (key, ttl) in enumerate((('all', '(a) theta RMSE vs truth, both layers'), ('l0', '(b) theta RMSE, layer 0 only'))):
    a = ax[0, q]
    for j, (k, col, nm) in enumerate(meth):
        a.bar(x + (j - 1.5) * .2, [P[m]['res']['rows'][k][key] for m in mir], .19, color=col, label=nm)
    a.set_xticks(x); a.set_xticklabels([lab[m] for m in mir]); a.set_ylabel('m3/m3'); a.set_title(ttl)
    if q == 0:
        a.legend(fontsize=7.5)
a = ax[0, 2]
for i, m in enumerate(mir):
    for q, (k, mk, nm) in enumerate((('d_global', 'o', 'global calibration'), ('d_loc', 's', 'localized calibration'))):
        v, lo, hi = P[m]['res'][k]
        a.errorbar(i + (q - .5) * .22, v, yerr=[[v - lo], [hi - v]], fmt=mk, capsize=3,
                   color=['#7f7f7f', '#e67e22', '#2c7fb8', '#27ae60'][i])
a.axhline(0, color='k', lw=.8); a.set_xticks(range(4)); a.set_xticklabels([lab[m] for m in mir])
a.set_ylabel('change in theta RMSE with the prior [m3/m3]')
a.set_title('(c) effect of the prior (95 % CI, cell bootstrap)\ncircle = global calibration, square = localized', fontsize=9)
# maps of mirror B, layer 0, epoch 2
d = P['B']; t, L = 1, 0
vm = 0.07
for q, (k, ttl) in enumerate((('global', 'global'), ('localized', 'localized c = 50 m'), ('localized+prior', 'localized + layer-0 prior'))):
    a = ax[1, q]
    e = d['th'][k][t, :, L] - d['TD'][t, :, L]
    ok = np.isfinite(e)
    sc = a.scatter(d['x'][ok] - d['x'].min(), d['y'][ok] - d['y'].min(), c=e[ok], s=42, marker='s', cmap='RdBu_r', vmin=-vm, vmax=vm)
    a.set_aspect('equal'); plt.colorbar(sc, ax=a, shrink=.75, label='m3/m3')
    a.set_title(f'({"def"[q]}) mirror B, layer 0, epoch 2: theta error, {ttl}\nRMSE {np.sqrt(np.mean(e[ok] ** 2)):.4f}', fontsize=9)
fig.suptitle('Layer-0 TDR prior inside the pipeline (--layer0-prior tdr): global and localized calibration, with and without', fontsize=10.5)
fig.tight_layout(rect=[0, 0, 1, .96])
fig.savefig('/mnt/user-data/outputs/fig11_layer0_prior_pipeline.png', dpi=135)
print('ok')

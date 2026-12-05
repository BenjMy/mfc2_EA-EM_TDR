import pickle, re, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False})
D = pickle.load(open('/tmp/exp2/out.pkl', 'rb'))
names = {'A': 'A  ramp, sigma_s only\n(sum varies +/-9 %)', 'B': 'B  ramp, sigma_s + sigma_w\n(sum varies x2)', 'C': 'C  broad lens, 14 stations\n(sum varies +47 %)'}
t, L = 1, 1
fig, ax = plt.subplots(3, 4, figsize=(15, 11))
for i, n in enumerate('ABC'):
    d = D[n]; x = d['x'] - d['x'].min(); y = d['y'] - d['y'].min(); res = d['res']
    ts = d['tsum'][:, L]; lo, hi = ts.min(), ts.max()
    fit = d['wl']['localized (CV pick)']; fs = fit[2, L] + fit[3, L]
    def sc(a, v, title, cmap, vmin, vmax, lab):
        ok = np.isfinite(v); m = a.scatter(x[ok], y[ok], c=v[ok], s=42, marker='s', cmap=cmap, vmin=vmin, vmax=vmax)
        a.set_title(title, fontsize=8.5); a.set_aspect('equal'); plt.colorbar(m, ax=a, shrink=.75, label=lab)
    sc(ax[i, 0], ts, f'{names[n]}\nTRUTH sigma_w + sigma_s, layer 1', 'YlOrBr', lo, hi, 'mS/m')
    r = res['corr']['localized (CV pick)'][1]
    sc(ax[i, 1], fs, f'fitted sum, localized c = {res["bw"]:g} m  (r = {r:+.2f})', 'YlOrBr', lo, hi, 'mS/m')
    for j, k in enumerate(('global', 'localized (CV pick)')):
        e = d['th'][k][t, :, L] - d['TT'][t, :, L]
        sc(ax[i, 2 + j], e, f'theta error, {k.replace("(CV pick)", f"c = {res["bw"]:g} m")}  (RMSE {np.sqrt(np.nanmean(e**2)):.4f})', 'RdBu_r', -.07, .07, 'm3/m3')
fig.suptitle('Layer 1, epoch 2 (Feb-21): can the localized calibration follow a feature in the identifiable sum sigma_w + sigma_s?', fontsize=10.5)
fig.tight_layout(rect=[0, 0, 1, .97]); fig.savefig('/mnt/user-data/outputs/fig6_localized_three_mirrors.png', dpi=130)

# ------------ summary figure
def sweep(path):
    s = open(path).read(); return [(float(a), float(b)) for a, b in re.findall(r'c=\s*([\d.]+)\s+LOO-CV RMSE=([\d.]+)', s)]
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
col = {'L': '#7f7f7f', 'A': '#e67e22', 'B': '#2c7fb8', 'C': '#27ae60'}
lab = {'L': 'first lens (4 stations)', 'A': 'A ramp, sigma_s', 'B': 'B ramp, sigma_s + sigma_w', 'C': 'C broad lens'}
paths = {'L': '/tmp/loc_cal.log', 'A': '/tmp/exp2/A_calsweep.log', 'B': '/tmp/exp2/B_calsweep.log', 'C': '/tmp/exp2/C_calsweep.log'}
for n, p in paths.items():
    sw = sweep(p); c = [a for a, b in sw]; v = np.array([b for a, b in sw]); ax[0].plot(c, v / v.max(), 'o-', color=col[n], label=lab[n])
    ax[0].plot(c[int(v.argmin())], v.min() / v.max(), '*', color=col[n], ms=14)
ax[0].set_xscale('log'); ax[0].set_xlabel('localization bandwidth c [m]'); ax[0].set_ylabel('leave-one-probe-out RMSE / its maximum'); ax[0].legend(fontsize=7.5)
ax[0].set_title('(a) cross-validation: only mirror B has an interior optimum (star = pick)')
w = .25
for i, n in enumerate('ABC'):
    res = D[n]['res']
    for j, (reg, nm) in enumerate((('d_all', 'all cells'), ('d_feat', 'feature cells'))):
        for q, k in enumerate(('localized (CV pick)', 'localized c=25')):
            v, lo, hi = res['rows'][k][reg]
            ax[1].errorbar(i + (j * 2 + q - 1.5) * .17, v, yerr=[[v - lo], [hi - v]], fmt='o' if q == 0 else 's', color=col[n], alpha=1 if j == 0 else .45, capsize=3,
                           label=None)
ax[1].axhline(0, color='k', lw=.8); ax[1].set_xticks(range(3)); ax[1].set_xticklabels([f"{n}: {lab[n]}" for n in 'ABC'], fontsize=7.5)
ax[1].set_ylabel('change in theta RMSE vs global  [m3/m3]   (negative = localized better)')
ax[1].set_title('(b) paired change (95 % CI, cell bootstrap): solid = all cells, faded = feature cells;\ncircle = CV-picked c, square = c = 25 m', fontsize=9)
fig.tight_layout(); fig.savefig('/mnt/user-data/outputs/fig7_localized_summary.png', dpi=140)

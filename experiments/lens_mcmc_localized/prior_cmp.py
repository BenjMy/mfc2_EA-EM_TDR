import glob, pickle, numpy as np
EP = ['1_2020-08-04', '4_2021-02-05', '6_2021-08-05', '7_2021-12-16']
rng = np.random.default_rng(0)
CFG = {
    'L': dict(gt='/tmp/exp3/L/d0p225_wslens/ground_truth/', gb='/tmp/mc/runs/0002*map', gbk='theta_calc',
              lb='/tmp/mc/runs/0004*map', new='/tmp/mc/runs/0009*map', bw0=80, bw1=120),
    'A': dict(gt='/tmp/exp3/A/rampA/ground_truth/', gb='/tmp/exp2/A/runs/0003*map', gbk='theta_calc_global',
              lb='/tmp/exp2/A/runs/0003*map', new='/tmp/exp2/A/runs/0006*map', bw0=80, bw1=80),
    'B': dict(gt='/tmp/exp3/B/rampB/ground_truth/', gb='/tmp/exp2/B/runs/0003*map', gbk='theta_calc_global',
              lb='/tmp/exp2/B/runs/0003*map', new='/tmp/exp2/B/runs/0006*map', bw0=50, bw1=50),
    'C': dict(gt='/tmp/exp3/C/lensC/ground_truth/', gb='/tmp/exp2/C/runs/0003*map', gbk='theta_calc_global',
              lb='/tmp/exp2/C/runs/0003*map', new='/tmp/exp2/C/runs/0006*map', bw0=120, bw1=120)}
out = {}
for n, c in CFG.items():
    Ob, Ol, On = [glob.glob(c[k])[0] + '/output_model' for k in ('gb', 'lb', 'new')]
    ref = np.load(Ob + '/reference_grid.npz'); x, y = ref['x'], ref['y']
    TD, TN, SS, SW, EC = [], [], [], [], []
    for e in EP:
        xy = np.load(f"{c['gt']}em_epoch{e}_xy.npy")
        nn = np.array([np.hypot(xy[:, 0] - a, xy[:, 1] - b).argmin() for a, b in zip(x, y)])
        TD.append(np.load(f"{c['gt']}em_epoch{e}_theta.npy")[nn])
        TN.append(np.load(f"{c['gt']}em_epoch{e}_theta_noisy.npy")[nn])
        EC.append(np.load(f"{c['gt']}em_epoch{e}_ec_true.npy")[nn])
        SS.append(np.load(f"{c['gt']}em_epoch{e}_ws_sigma_s.npy")[nn])
        SW.append(np.load(f"{c['gt']}em_epoch{e}_ws_sigma_w.npy")[nn])
    TD, TN, EC = map(np.array, (TD, TN, EC))
    ts = (np.array(SS) + np.array(SW))[0]
    feat = np.broadcast_to((ts > 1.1 * ts.min(axis=0))[None], TD.shape)
    th = {'global': np.load(Ob + '/' + c['gbk'] + '.npy'), 'localized': np.load(Ol + '/theta_calc.npy'),
          'global+prior': np.load(On + '/theta_calc_global.npy'), 'localized+prior': np.load(On + '/theta_calc.npy')}
    ecn = np.load(On + '/ec_optimal.npy'); eco = np.load(Ob + '/ec_optimal.npy')
    ok = np.isfinite(TD)
    for v in th.values():
        ok = ok & np.isfinite(v)

    def rm(a, T, m):
        return float(np.sqrt(np.nanmean(np.where(m, (a - T) ** 2, np.nan))))

    res = dict(bw=(c['bw0'], c['bw1']), rows={})
    for k, v in th.items():
        res['rows'][k] = {'all': rm(v, TD, ok), 'l0': rm(v[..., 0], TD[..., 0], ok[..., 0]),
                          'l1': rm(v[..., 1], TD[..., 1], ok[..., 1]), 'feat': rm(v, TD, ok & feat),
                          'noisy': rm(v, TN, ok)}
    ncell = len(x)

    def boot(a, b, m):
        d = []
        for _ in range(500):
            ci = rng.integers(0, ncell, ncell)
            mm = m[:, ci]
            d.append(np.sqrt(((a - TD) ** 2)[:, ci][mm].mean()) - np.sqrt(((b - TD) ** 2)[:, ci][mm].mean()))
        return (float(np.mean(d)), *np.percentile(d, [2.5, 97.5]))

    res['d_global'] = boot(th['global+prior'], th['global'], ok)
    res['d_loc'] = boot(th['localized+prior'], th['localized'], ok)
    res['d_loc_vs_glob_prior'] = boot(th['localized+prior'], th['global+prior'], ok)
    res['d_loc_vs_glob_prior_feat'] = boot(th['localized+prior'], th['global+prior'], ok & feat)
    mm = np.isfinite(EC[..., 0]) & np.isfinite(ecn[..., 0]) & np.isfinite(eco[..., 0])
    res['ec0'] = (float(np.sqrt(np.mean(((eco - EC)[..., 0])[mm] ** 2))), float(np.sqrt(np.mean(((ecn - EC)[..., 0])[mm] ** 2))))
    out[n] = dict(res=res, th=th, TD=TD, x=x, y=y, feat=feat, ok=ok)
    print(f"\n=== {n} (CV-picked c without prior {c['bw0']} m, with prior {c['bw1']} m); layer-0 map EC RMSE {res['ec0'][0]:.2f} -> {res['ec0'][1]:.2f} mS/m")
    for k, r in res['rows'].items():
        print(f"   {k:16s} theta RMSE all {r['all']:.4f}  layer0 {r['l0']:.4f}  layer1 {r['l1']:.4f}  feature {r['feat']:.4f}   (vs noisy theta {r['noisy']:.4f})")
    print("   prior effect, global   calibration: change in theta RMSE %+.4f [%+.4f,%+.4f]" % res['d_global'])
    print("   prior effect, localized calibration:                     %+.4f [%+.4f,%+.4f]" % res['d_loc'])
    print("   localized vs global, both WITH prior:                    %+.4f [%+.4f,%+.4f]   feature cells %+.4f [%+.4f,%+.4f]" % (res['d_loc_vs_glob_prior'] + res['d_loc_vs_glob_prior_feat']))
pickle.dump(out, open('/tmp/priorcmp.pkl', 'wb'))

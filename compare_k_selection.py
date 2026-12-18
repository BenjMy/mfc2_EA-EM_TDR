#!/usr/bin/env python
"""
compare_k_selection.py -- tabulate (and plot) runs that differ in the Step 5 stack-depth selection K_stack
(``--k-selection global`` vs ``localized-loo``),.

    python compare_k_selection.py global=RUN_A localized-loo=RUN_B [--csv out.csv] [--plot out.png]

RUN_* is a pipeline output directory (the one holding ``output_model/``) or an ``output_model`` directory.
Read only: nothing is recomputed. Per run: K_stack, number of ensemble members, minimum probe RMSE
of the global fit, the leave-one-probe-out curve minimum (localized-loo runs), mean / max of the CV map.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np


def _load(d: str, name: str):
    p = os.path.join(d, f"{name}.npy")
    return np.load(p) if os.path.exists(p) else None


def model_dir(path: str) -> str:
    """``path`` or ``path/output_model``, whichever holds K.npy."""
    for cand in (path, os.path.join(path, "output_model")):
        if os.path.exists(os.path.join(cand, "K.npy")):
            return cand
    raise FileNotFoundError(f"no K.npy in '{path}' or '{path}/output_model' (is it a finished run?)")


def summarise(label: str, path: str) -> dict:
    d = model_dir(path)
    K = _load(d, "K")
    cv = _load(d, "cv_map")
    g = _load(d, "rmse_by_k_global")
    loo = _load(d, "rmse_by_k_localized_loo")
    members = _load(d, "member_rmse")
    rmse = _load(d, "rmse")
    out = {
        "label": label,
        "K_stack": int(np.ravel(K)[0]) if K is not None else None,
        "n_members": int(np.size(members)) if members is not None else (int(np.size(g)) if g is not None else None),
        "rmse_selected": float(np.nanmean(rmse)) if rmse is not None else None,
        "global_min_rmse": float(np.nanmin(g)) if g is not None and np.isfinite(g).any() else None,
        "global_argmin_K": int(np.nanargmin(g)) + 1 if g is not None and np.isfinite(g).any() else None,
        "loo_min_rmse": float(np.nanmin(loo)) if loo is not None and np.isfinite(loo).any() else None,
        "loo_argmin_K": int(np.nanargmin(loo)) + 1 if loo is not None and np.isfinite(loo).any() else None,
        "cv_mean": float(np.nanmean(cv)) if cv is not None and np.isfinite(cv).any() else None,
        "cv_max": float(np.nanmax(cv)) if cv is not None and np.isfinite(cv).any() else None,
        "_global_curve": g, "_loo_curve": loo,
    }
    return out


def _fmt(v) -> str:
    return "-" if v is None else (f"{v:.5g}" if isinstance(v, float) else str(v))


COLUMNS = ["label", "K_stack", "n_members", "rmse_selected", "global_min_rmse", "global_argmin_K",
           "loo_min_rmse", "loo_argmin_K", "cv_mean", "cv_max"]


def table(rows: list[dict]) -> str:
    cells = [COLUMNS] + [[_fmt(r[c]) for c in COLUMNS] for r in rows]
    w = [max(len(row[i]) for row in cells) for i in range(len(COLUMNS))]
    return "\n".join("  ".join(c.ljust(w[i]) for i, c in enumerate(row)) for row in cells)


def plot(rows: list[dict], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for r in rows:
        for curve, ls, tag in ((r["_global_curve"], "-", "global fit"), (r["_loo_curve"], "--", "localized LOO")):
            if curve is not None:
                ax.plot(np.arange(1, len(curve) + 1), curve, ls, marker="o", ms=3, label=f"{r['label']}: {tag}")
        if r["K_stack"]:
            ax.axvline(r["K_stack"], color="grey", lw=0.6, ls=":")
    ax.set_xlabel("K_stack (members averaged)")
    ax.set_ylabel("probe RMSE [m3/m3]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", metavar="LABEL=RUN_DIR")
    ap.add_argument("--csv", default=None, help="write the table to this CSV")
    ap.add_argument("--plot", default=None, help="write RMSE-vs-K_stack curves to this PNG")
    args = ap.parse_args(argv)
    rows = []
    for spec in args.runs:
        if "=" not in spec:
            ap.error(f"'{spec}': expected LABEL=RUN_DIR")
        label, path = spec.split("=", 1)
        try:
            rows.append(summarise(label, path))
        except FileNotFoundError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
    print(table(rows))
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(rows)
    if args.plot:
        plot(rows, args.plot)
    return 0


if __name__ == "__main__":
    sys.exit(main())

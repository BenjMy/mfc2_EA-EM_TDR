#!/usr/bin/env python3
"""
clean_old_figures.py -- list (and with --delete remove) the OLD-STYLE map figures of finished 2-D runs.

Since the "one figure style" change (unified_maps.py, Dec 2026) a 2-D run writes its theta / EC / Waxman-Smits maps
only as ``maps/map_*_t<t>_L<L>.png`` / ``maps/map_vs_truth_*`` (+ ``calibration_vs_truth_*``). Run folders made
before that still hold the old figures, which are no longer updated and are easy to mistake for current results:

  water_content_*.png                 xy / xz / paired / layers / mae / rmse / cv / pctdiff / truth / imshow_binned
                                      (also the stage copies under swc_stages/)
  ws_params_xy_*.png, ws_params_xz_*.png
  initial_model_vs_true_ec_xz_*.png, initial_eca_vs_true_eca_*.png
  truth/truth_xy.png, truth/truth_ws_params.png   (mirror truth, now truth_t<t>_L<L>.png / truth_ws_L<L>.png)

Only 2-D runs are touched: a run folder is any folder with a ``run_manifest.json`` or a ``pipeline_report_*.md``;
its mode is read from the manifest (``"mode": "2D"``). Without a manifest it counts as 2-D only when it holds a
``water_content_xy_*.png`` (plan-view figures exist only in 2-D runs). 1-D (transect) runs keep their XZ figures,
which are still current.

    python clean_old_figures.py mfc2_outputs                # list what would go, delete nothing
    python clean_old_figures.py mfc2_outputs --delete       # delete it
"""
from __future__ import annotations

import argparse
import fnmatch
import glob
import json
import os
import sys

OLD_PATTERNS = (
    "water_content_*.png",
    "ws_params_xy_*.png",
    "ws_params_xz_*.png",
    "initial_model_vs_true_ec_xz_*.png",
    "initial_eca_vs_true_eca_*.png",
    "truth_xy.png",                     # truth/ of a synthetic mirror run (now truth_t<t>_L<L>.png)
    "truth_ws_params.png",              # (now truth_ws_L<L>.png)
)


def is_run_dir(path: str) -> bool:
    return (os.path.isfile(os.path.join(path, "run_manifest.json"))
            or bool(glob.glob(os.path.join(path, "pipeline_report_*.md"))))


def run_mode(run_dir: str) -> str | None:
    """'2D' / '1D' from the manifest; None when there is no readable manifest."""
    try:
        with open(os.path.join(run_dir, "run_manifest.json"), encoding="utf-8") as f:
            mode = json.load(f).get("mode")
        return str(mode).upper() if mode else None
    except (OSError, ValueError):
        return None


def _old_files(run_dir: str) -> list[str]:
    """Old-style figures anywhere below ``run_dir``, without descending into nested run folders."""
    out = []
    for root, dirs, files in os.walk(run_dir):
        if root != run_dir and is_run_dir(root):
            dirs[:] = []
            continue
        out += [os.path.join(root, f) for f in files if any(fnmatch.fnmatch(f, p) for p in OLD_PATTERNS)]
    return sorted(out)


def old_figures(run_dir: str) -> list[str]:
    """The old-style figures of one run folder ([] for a 1-D run)."""
    files = _old_files(run_dir)
    mode = run_mode(run_dir)
    if mode is None:
        mode = "2D" if any(os.path.basename(f).startswith("water_content_xy_") for f in files) else "1D"
    return files if mode == "2D" else []


def find_run_dirs(root: str) -> list[str]:
    return sorted(d for d, _, _ in os.walk(root) if is_run_dir(d))


def clean(root: str, delete: bool = False, log=print) -> list[str]:
    """List (``delete=False``) or remove the old-style figures of every 2-D run under ``root``; returns the paths."""
    found = []
    for run in find_run_dirs(root):
        files = old_figures(run)
        if not files:
            continue
        log(f"{run}: {len(files)} old-style figure(s)")
        for f in files:
            log(f"  {'deleted' if delete else 'would delete'}: {os.path.relpath(f, run)}")
            if delete:
                os.remove(f)
        found += files
    verb = "deleted" if delete else "found (run again with --delete to remove them)"
    log(f"[clean-old] {len(found)} old-style figure(s) {verb}")
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("roots", nargs="+", help="output folder(s) to search (a run folder or any parent of run folders)")
    ap.add_argument("--delete", action="store_true", help="remove the files (default: only list them)")
    args = ap.parse_args(argv)
    for r in args.roots:
        if not os.path.isdir(r):
            print(f"!!! not a folder: {r}", file=sys.stderr)
            return 2
    for r in args.roots:
        clean(r, delete=args.delete)
    return 0


if __name__ == "__main__":
    sys.exit(main())

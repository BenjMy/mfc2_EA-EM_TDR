#!/usr/bin/env python3
"""
em_identifiability.py -- how many layer conductivities can the EM data resolve?
==============================================================================

Pre-flight check of a layer design (``depths0``) for a coil set and a forward
model. It builds the Jacobian d(ECa_coil) / d(EC_layer) by finite differences
around a homogeneous reference model, takes its singular values and counts the
ones above ``rel_tol`` x the largest: that is the number of independent
combinations of layer EC the data constrain.

Why it matters: the GEM-2 channels share one geometry (HCP, 1.66 m, 1 m height)
and differ only in frequency. Under the CS forward model the depth sensitivity
does not depend on frequency, so the Jacobian has rank 1 whatever the number of
layers: a 3- or 4-layer inversion then returns its prior / start model. FSlin
keeps the frequency dependence (rank 2 to 3 for the lens designs).

    python em_identifiability.py --depths0 0.225 0.6 --forward CS FSlin
"""
from __future__ import annotations

import argparse
import contextlib
import io

import numpy as np

GEM2_COILS = ["HCP1.66f425h1", "HCP1.66f1525h1", "HCP1.66f5325h1",
              "HCP1.66f18325h1", "HCP1.66f63025h1", "HCP1.66f92775h1"]
REL_TOL = 0.01


def _forward(model, depths0, coils, forward_model):
    from emagpy import Problem
    k = Problem()
    with contextlib.redirect_stdout(io.StringIO()):
        res = k.forward(forwardModel=forward_model, coils=list(coils),
                        models=[np.atleast_2d(np.asarray(model, float))],
                        depths=[np.atleast_2d(np.asarray(depths0, float))])
    return np.asarray(res[0].values, float).ravel()


def jacobian(depths0, coils=GEM2_COILS, forward_model="CS", ref_ec=50.0, step=0.01) -> np.ndarray:
    """(n_coils, n_layers) d(ECa) / d(EC) around a homogeneous ``ref_ec`` [mS/m] model."""
    n = len(depths0) + 1
    m0 = np.full(n, float(ref_ec))
    d0 = _forward(m0, depths0, coils, forward_model)
    cols = []
    for j in range(n):
        m = m0.copy()
        m[j] *= 1 + step
        cols.append((_forward(m, depths0, coils, forward_model) - d0) / (step * m0[j]))
    return np.array(cols).T


def identifiability(depths0, coils=GEM2_COILS, forward_model="CS", ref_ec=50.0,
                    rel_tol=REL_TOL) -> dict:
    """{'n_layers', 'rank', 'singular_values', 'layer_weight', 'ok'} of one design."""
    J = jacobian(depths0, coils, forward_model, ref_ec)
    sv = np.linalg.svd(J, compute_uv=False)
    rank = int(np.sum(sv > rel_tol * sv[0])) if sv.size and sv[0] > 0 else 0
    weight = np.abs(J).mean(axis=0)
    n = len(depths0) + 1
    return {"n_layers": n, "rank": rank, "forward_model": forward_model,
            "singular_values": [float(v) for v in sv],
            "layer_weight": [float(v) for v in weight / weight.sum()],
            "ok": rank >= n}


def summary_line(res: dict) -> str:
    sv = ", ".join(f"{v:.3g}" for v in res["singular_values"])
    w = ", ".join(f"{v:.2f}" for v in res["layer_weight"])
    tail = ("" if res["ok"] else
            f" -- WARNING: {res['n_layers']} layers but only {res['rank']} independent combination(s) of layer EC "
            "resolvable; the rest is set by the start model / regularisation (alpha)")
    return (f"{res['forward_model']}: {res['rank']} of {res['n_layers']} layers resolvable "
            f"(singular values {sv}; relative layer sensitivity {w}){tail}")


def coils_of_survey(fname: str, em_unit: str = "ppm") -> list[str]:
    """Coil names EMagPy reads from one survey file."""
    from emagpy import Problem
    k = Problem()
    with contextlib.redirect_stdout(io.StringIO()):
        k.createSurvey(fname, unit=em_unit)
    return list(k.surveys[0].coils)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--depths0", nargs="+", type=float, required=True)
    ap.add_argument("--forward", nargs="+", default=["CS", "FSlin"])
    ap.add_argument("--ref-ec", type=float, default=50.0, help="homogeneous reference EC [mS/m] (default 50)")
    ap.add_argument("--coils", nargs="+", default=None, help="EMagPy coil names (default: the GEM-2 channels)")
    ap.add_argument("--instrument", default=None, choices=("gem2", "cmd6l"),
                    help="use this instrument's coils instead of --coils (see em_instruments.py)")
    ap.add_argument("--orientation", default="HCP", choices=("HCP", "VCP", "both"))
    ap.add_argument("--height", type=float, default=None, help="instrument height [m] (default: the instrument's)")
    a = ap.parse_args(argv)
    if a.instrument:
        import em_instruments
        a.coils = em_instruments.coils(a.instrument, a.orientation, a.height)
    elif a.coils is None:
        a.coils = GEM2_COILS
    for fm in a.forward:
        print(summary_line(identifiability(a.depths0, a.coils, fm, a.ref_ec)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

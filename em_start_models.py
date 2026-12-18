"""
em_start_models.py -- Step-1 starting models from the ECa level of each survey
=============================================================================

Scenario key ``start_eca_factors`` (e.g. ``[0.5, 2.0]``): every ensemble member
starts from a homogeneous model at factor x the median ECa of the survey it
inverts, clipped to ``cond_ranges``. The default (no key) starts members at the
``cond_ranges`` ends (0.01 / 300 mS/m); a layer the data barely constrain then
stays near its start value, which is how the 3- and 4-layer lens runs ended up
with a too-conductive top layer.

The member keeps its factor as its ``conds0`` label (so ``--stage map`` can match
members); ``EcaStart.conds0`` turns the label into EC values per survey.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np


def median_eca(fname: str, em_unit: str = "ppm") -> float:
    """Median ECa [mS/m] over every coil and point of one survey file, as EMagPy reads it."""
    from emagpy import Problem
    k = Problem()
    with contextlib.redirect_stdout(io.StringIO()):
        k.createSurvey(fname, unit=em_unit)
    s = k.surveys[0]
    return float(np.nanmedian(s.df[s.coils].to_numpy(dtype=float)))


def start_model(factor_label, eca: float, cond_ranges) -> list[float]:
    """Homogeneous start model: label[i] x ``eca`` clipped to cond_ranges[i]."""
    out = []
    for f, rng in zip(factor_label, cond_ranges):
        lo, hi = float(rng[0]), float(rng[-1])
        out.append(round(float(np.clip(float(f) * eca, lo, hi)), 3))
    return out


class EcaStart:
    """Start models per survey, the median ECa read once per file."""

    def __init__(self, cond_ranges, em_unit: str = "ppm"):
        self.cond_ranges = cond_ranges
        self.em_unit = em_unit
        self._eca: dict[str, float] = {}

    def eca(self, fname) -> float:
        key = str(fname)
        if key not in self._eca:
            self._eca[key] = median_eca(key, self.em_unit)
        return self._eca[key]

    def conds0(self, fname, factor_label) -> list[float]:
        return start_model(factor_label, self.eca(fname), self.cond_ranges)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
em_instruments.py
=================
The EMI instruments the synthetic mirrors can simulate, as EMagPy coil lists.

* ``gem2``  -- Geophex GEM-2 as used at MFC2: ONE coil pair (HCP, 1.66 m) read at six frequencies.
  Exported as quadrature ppm columns ``Q_<f>Hz`` (what the real files hold).
* ``cmd6l`` -- GF Instruments CMD Mini-Explorer 6L: six receivers at 0.20, 0.33, 0.50, 0.72, 1.03 and 1.50 m
  from the transmitter, one frequency (30 kHz), read in HCP (GF "H", vertical dipoles, depth range ~1.5 s) or
  VCP (GF "L", horizontal dipoles, ~0.75 s). One orientation per pass; ``both`` = two passes, 12 channels.
  The instrument exports ECa [mS/m] directly, so the mirror writes ECa columns named by EMagPy coil
  (``HCP0.2f30000h0.1`` ...), which EMagPy reads with no unit conversion.

Sources for the 6L geometry: GF / distributor spec sheets (coil spacing 0.20-1.50 m, depth ranges
0.3/0.15 ... 2.3/1.1 m) and Frontiers in Soil Science 2024 (doi 10.3389/fsoil.2024.1346028). The 30 kHz
frequency is the one reported for the CMD Mini-Explorer family (Wolf et al. 2024, Sensors); with the 6L's
short spacings the response is in the low-induction-number regime, so the exact value barely matters.

Why it matters: the GEM-2 channels differ only in frequency, so under the CS (McNeill) forward model they
are one datum (rank 1) and cannot separate layers; the 6L spacings each see a different depth.
"""
from __future__ import annotations

import re

INSTRUMENTS = ("gem2", "cmd6l")
ORIENTATIONS = ("HCP", "VCP", "both")

GEM2_FREQS = (425, 1525, 5325, 18325, 63025, 92775)     # Hz
GEM2_SEP = 1.66                                          # m
GEM2_HEIGHT = 1.0                                        # m, real MFC2 survey (coil names ...h1)

CMD6L_SEPS = (0.20, 0.33, 0.50, 0.72, 1.03, 1.50)        # m
CMD6L_FREQ = 30000                                       # Hz
CMD6L_HEIGHT = 0.1                                       # m, sled / close to the ground

DEFAULT_NOISE = {           # (relative, absolute mS/m) ECa noise
    "gem2": (0.03, 0.0),
    "cmd6l": (0.03, 0.5),   # GF: +-4 % at 50 mS/m; the absolute floor matters for the small coils
}

# EMagPy coil-column name, e.g. HCP1.66f425h1, VCP0.2f30000h0.1, HCP1.66f425h1_quad
COIL_RE = re.compile(r"^(HCP|VCP|PRP)(\d+(?:\.\d+)?)f(\d+(?:\.\d+)?)h(-?\d+(?:\.\d+)?)(_inph|_quad)?$")


def _g(v: float) -> str:
    return f"{v:g}"


def coil_name(orientation: str, sep: float, freq: float, height: float) -> str:
    return f"{orientation}{_g(sep)}f{_g(freq)}h{_g(height)}"


def coils(instrument: str = "gem2", orientation: str = "HCP", height: float | None = None) -> list[str]:
    """EMagPy coil names of ``instrument`` (``orientation`` HCP / VCP / both, ``height`` [m] above ground)."""
    if instrument not in INSTRUMENTS:
        raise ValueError(f"unknown instrument {instrument!r}; choose from {INSTRUMENTS}")
    if orientation not in ORIENTATIONS:
        raise ValueError(f"unknown orientation {orientation!r}; choose from {ORIENTATIONS}")
    if height is not None and height < 0:
        raise ValueError("height must be >= 0")
    ors = ("HCP", "VCP") if orientation == "both" else (orientation,)
    if instrument == "gem2":
        h = GEM2_HEIGHT if height is None else height
        return [coil_name(o, GEM2_SEP, f, h) for o in ors for f in GEM2_FREQS]
    h = CMD6L_HEIGHT if height is None else height
    return [coil_name(o, s, CMD6L_FREQ, h) for o in ors for s in CMD6L_SEPS]


def parse_coil(name: str) -> dict:
    """``'VCP0.2f30000h0.1'`` -> {orientation, sep, freq, height, suffix}; ValueError if not a coil name."""
    m = COIL_RE.match(str(name).strip())
    if not m:
        raise ValueError(f"not an EMagPy coil name: {name!r}")
    o, s, f, h, suf = m.groups()
    return {"orientation": o, "sep": float(s), "freq": float(f), "height": float(h), "suffix": suf or ""}


def is_coil_column(name: str) -> bool:
    return COIL_RE.match(str(name).strip()) is not None


def is_gem2_default(instrument: str, orientation: str, height: float | None) -> bool:
    """True for today's mirror setup (GEM-2, HCP, 1 m): the mirror then keeps its legacy Q_<f>Hz export."""
    return instrument == "gem2" and orientation == "HCP" and (height is None or height == GEM2_HEIGHT)


def tag(instrument: str, orientation: str, height: float | None) -> str:
    """Mirror-tag part ('' for the legacy GEM-2 setup), e.g. '6lH', '6lV', '6lHV', 'gem2h0p1', '6lHh0p2'."""
    if is_gem2_default(instrument, orientation, height):
        return ""
    o = {"HCP": "H", "VCP": "V", "both": "HV"}[orientation]
    if instrument == "gem2":
        t = "gem2" + ("" if orientation == "HCP" else o)
        default_h = GEM2_HEIGHT
    else:
        t = "6l" + o
        default_h = CMD6L_HEIGHT
    if height is not None and height != default_h:
        t += "h" + _g(height).replace(".", "p")
    return t

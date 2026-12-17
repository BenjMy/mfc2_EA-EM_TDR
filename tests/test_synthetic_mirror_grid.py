"""generate_synthetic_real_mirror --layout grid: one regular grid, identical in every epoch (emagpy stubbed)."""
import os
import sys
import types

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def gen():
    """The generator with a stub emagpy (only the forward model / eca2Q are replaced; no inversion is run here)."""
    saved = {k: sys.modules.get(k) for k in ("emagpy", "emagpy.invertHelper")}

    class _Res:
        def __init__(self, n):
            self.values = np.full((n, 6), 10.0)

    class _Problem:
        def forward(self, *a, models=None, **k):        # one row per model row, as emagpy
            return [_Res(len(np.atleast_2d(models[0])) if models else 1)]

    em = types.ModuleType("emagpy")
    em.Problem = _Problem
    ih = types.ModuleType("emagpy.invertHelper")
    ih.eca2Q = lambda eca, sep, freq: np.asarray(eca) * 1e-3
    em.invertHelper = ih
    sys.modules.update({"emagpy": em, "emagpy.invertHelper": ih})
    sys.modules.pop("generate_synthetic_real_mirror", None)
    sys.path.insert(0, ROOT)
    try:
        import generate_synthetic_real_mirror as g
        yield g
    finally:
        sys.modules.pop("generate_synthetic_real_mirror", None)
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_regular_grid_is_regular_and_inside(gen):
    x0, x1, y0, y1 = gen.grid_footprint()
    x, y = gen.regular_grid(x0, x1, y0, y1, 20.0)
    assert x.min() >= x0 and x.max() <= x1 and y.min() >= y0 and y.max() <= y1
    assert np.allclose(np.diff(np.unique(np.round(x, 6))), 20.0) and np.allclose(np.diff(np.unique(np.round(y, 6))), 20.0)
    assert len(x) == len(np.unique(np.round(x, 6))) * len(np.unique(np.round(y, 6)))     # full lattice, no holes
    with pytest.raises(ValueError):
        gen.regular_grid(x0, x1, y0, y1, 0.0)


def test_default_spacing_gives_about_max_points(gen):
    x0, x1, y0, y1 = gen.grid_footprint()
    x, _ = gen.regular_grid(x0, x1, y0, y1, gen.default_grid_spacing(150))
    assert 100 <= len(x) <= 220


def test_grid_layout_is_constant_across_epochs(gen, tmp_path):
    gen.generate_em_surveys(str(tmp_path), scale=0.01, max_points=60, eca_noise_level=0.0, seed=1,
                            layout="grid", grid_spacing=40.0)
    files = sorted(os.listdir(tmp_path / "EMI_MFC2_synthetic"))
    assert len(files) == len(gen.REAL_EM_EPOCHS)
    xy = [pd.read_csv(tmp_path / "EMI_MFC2_synthetic" / f, sep=";")[["X", "Y"]].to_numpy() for f in files]
    assert all(a.shape == xy[0].shape and np.allclose(a, xy[0]) for a in xy)             # same points, every epoch (also epoch 3)


def test_random_layout_unchanged(gen, tmp_path):
    gen.generate_em_surveys(str(tmp_path), scale=0.01, max_points=60, eca_noise_level=0.0, seed=1)
    files = sorted(os.listdir(tmp_path / "EMI_MFC2_synthetic"))
    n = [len(pd.read_csv(tmp_path / "EMI_MFC2_synthetic" / f, sep=";")) for f in files]
    assert len(set(n)) > 1                                                                # legacy: counts differ per epoch
    with pytest.raises(ValueError):
        gen.generate_em_surveys(str(tmp_path), 0.01, 60, 0.0, 1, layout="hex")

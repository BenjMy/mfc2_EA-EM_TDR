"""plots/synthetic_truth.py: the truth folder figures in the unified_maps.py style."""
import os

import pytest

pytest.importorskip("emagpy")      # the WS constants come from the generator, which imports emagpy

from plots import synthetic_truth as st  # noqa: E402

GT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                  "mfc2_synthetic", "d0p225_wslens", "ground_truth")


@pytest.mark.skipif(not os.path.isdir(GT), reason="lens mirror not in the checkout")
def test_truth_maps_unified_names_and_no_old_files(tmp_path):
    paths = st.plot_truth_maps(GT, str(tmp_path), log=lambda m: None)
    names = sorted(os.path.basename(p) for p in paths)
    eps = st.load_epochs(GT)
    nl = eps[0]["theta"].shape[1]
    expected = sorted([f"truth_t{t}_L{l}.png" for t in range(len(eps)) for l in range(nl)]
                      + [f"truth_ws_L{l}.png" for l in range(nl)] + ["truth_xz.png"])
    assert names == expected
    assert all(os.path.getsize(p) > 0 for p in paths)
    assert not (tmp_path / "truth_xy.png").exists() and not (tmp_path / "truth_ws_params.png").exists()


@pytest.mark.skipif(not os.path.isdir(GT), reason="lens mirror not in the checkout")
def test_epoch_figure_has_six_panels_with_noise(tmp_path):
    import matplotlib.pyplot as plt
    eps = st.load_epochs(GT)
    assert {"theta_noisy", "ec_true", "ec_det"} <= set(eps[0])
    seen = {}
    real = plt.Figure.savefig

    def spy(fig, *a, **kw):
        seen["titles"] = [ax.get_title() for ax in fig.axes if ax.get_label() != "<colorbar>" and ax.get_title()]
        return real(fig, *a, **kw)

    plt.Figure.savefig = spy
    try:
        st.fig_unified_epoch_layer(eps, 1, 0, None, str(tmp_path / "t.png"))
    finally:
        plt.Figure.savefig = real
    assert len(seen["titles"]) == 6
    assert "TRUTH: theta" in seen["titles"][0] and "noisy - true theta" in seen["titles"][4]

"""Temperature correction of the inverted EC (em_methodology.apply_temperature_correction)."""
import numpy as np
import pytest

from em_methodology import apply_temperature_correction


def test_round_trip_recovers_the_ec_at_reference_temperature():
    ec_ref = np.full((1, 3, 2), 50.0)
    for temp in (5.0, 20.0, 30.0):
        measured = ec_ref * (1.0 + 0.023 * (temp - 20.0))
        np.testing.assert_allclose(apply_temperature_correction(measured, temp), ec_ref)


def test_warm_soil_is_corrected_down_and_cold_soil_up():
    ec = np.full((1, 3, 2), 50.0)
    assert (apply_temperature_correction(ec, 28.0) < ec).all()
    assert (apply_temperature_correction(ec, 8.0) > ec).all()


def test_one_temperature_per_survey():
    ec = np.full((4, 7, 5, 2), 50.0)
    temps = np.array([27.0, 16.0, 10.0, 8.0, 15.0, 28.0, 9.0])
    out = apply_temperature_correction(ec, temps)
    assert out.shape == ec.shape
    expected = 50.0 / (1.0 + 0.023 * (temps - 20.0))
    np.testing.assert_allclose(out, np.broadcast_to(expected[None, :, None, None], ec.shape))


def test_one_temperature_per_horizon_and_per_survey_and_horizon():
    ec = np.full((4, 7, 5, 2), 50.0)
    per_layer = apply_temperature_correction(ec, [28.0, 20.0])
    assert (per_layer[..., 0] < 50.0).all()
    np.testing.assert_allclose(per_layer[..., 1], 50.0)
    np.testing.assert_allclose(apply_temperature_correction(ec, np.tile([28.0, 20.0], (7, 1))), per_layer)


def test_bad_shape_is_rejected():
    with pytest.raises(ValueError):
        apply_temperature_correction(np.ones((4, 7, 5, 2)), np.ones(3))

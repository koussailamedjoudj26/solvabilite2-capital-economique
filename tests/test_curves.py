import numpy as np
import pytest

from capeco.curves import (
    SmithWilson,
    alternative_rates,
    current_shocks,
    discount_factors,
    review_shocks,
    spot_rates,
)
from capeco.data import svensson_rates


def test_discounts_and_rates_are_inverse(market_rates):
    np.testing.assert_allclose(spot_rates(discount_factors(market_rates)), market_rates)


def test_smith_wilson_fits_liquid_rates_and_converges(market_rates):
    model = SmithWilson.calibrate(market_rates, 0.033, 20, 40)
    rates = model.rates(market_rates)
    np.testing.assert_allclose(rates[:20], market_rates[:20], atol=1e-10)
    discounts = model.discounts(market_rates)
    forward = np.log(discounts[59] / discounts[60])
    assert abs(forward - np.log(1.033)) <= 1.01e-4


def test_flat_curve_at_ufr_stays_flat():
    flat = np.full(30, 0.033)
    model = SmithWilson.calibrate(flat, 0.033, 20, 40)
    np.testing.assert_allclose(model.rates(flat), 0.033, atol=1e-10)
    np.testing.assert_allclose(alternative_rates(flat, 0.033), 0.033, atol=1e-10)


def test_current_shocks_have_a_one_point_minimum():
    up, down = current_shocks(np.array([0.01, 0.03, -0.01]))
    np.testing.assert_allclose(up, [0.02, 0.051, 0.0])
    np.testing.assert_allclose(down, [0.0025, 0.0105, -0.01])


def test_review_shocks_respect_the_floor():
    up, down = review_shocks(np.full(30, -0.01), 0.033)
    assert down[0] == pytest.approx(-0.0125)
    assert down[19] == pytest.approx(-0.00893)
    assert up[0] == pytest.approx(-0.01 * 1.61 + 0.0214)


def test_svensson_level_only():
    parameters = np.array([[3.0, 0.0, 0.0, 0.0, 1.0, 5.0]])
    rates = svensson_rates(parameters, np.arange(1, 31))
    np.testing.assert_allclose(rates, np.expm1(0.03))

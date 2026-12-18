import numpy as np
import pandas as pd
import pytest

from capeco.calibration import Marginal, nearest_correlation, property_volatility
from capeco.capital import euler_allocation, quantile_interval, tail_value_at_risk, value_at_risk
from capeco.internal_model import RISKS, InternalModel, annual_maximum_tail
from capeco.life import Assumptions
from capeco.reinsurance import Programme


@pytest.fixture(scope="module")
def model(company, calibration):
    return InternalModel(company, calibration)


@pytest.fixture(scope="module")
def simulation(model):
    return model.simulate(n=20000)


def test_marginal_recovers_its_parameters():
    x = 0.02 * np.random.default_rng(0).standard_t(5, 50_000)
    law = Marginal.fit(x, 3)
    assert law.degrees == pytest.approx(5, rel=0.15)
    assert law.quantile(0.995) == pytest.approx(0.02 * 4.032, rel=0.05)


def test_nearest_correlation_is_valid():
    impossible = np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]])
    fixed = nearest_correlation(impossible)
    np.testing.assert_allclose(np.diag(fixed), 1)
    assert np.linalg.eigvalsh(fixed).min() > 0


def test_desmoothing_restores_volatility():
    rng = np.random.default_rng(1)
    true, smooth = 0.02 * rng.standard_normal(20_000), [0.0]
    for value in true:
        smooth.append(0.7 * smooth[-1] + 0.3 * value)
    volatility, smoothing = property_volatility(pd.Series(np.exp(np.cumsum(smooth))))
    assert smoothing == pytest.approx(0.7, abs=0.02)
    assert volatility == pytest.approx(0.04, rel=0.05)


def test_return_periods():
    frequency, index = annual_maximum_tail(30, 130, 8)
    for size, period in ((30, 10), (130, 200)):
        assert 1 - np.exp(-frequency * (size / 8) ** -index) == pytest.approx(1 / period)


def test_reinsurance():
    programme = Programme(20, 180, 0.5, 25, 5)
    np.testing.assert_allclose(programme.storm(np.array([10, 100, 250])), [10, 20, 70])
    np.testing.assert_allclose(programme.natcat(np.array([20, 100])), [10, 25])


def test_uniforms_follow_the_correlation(model):
    from scipy.special import ndtri

    u = model.uniforms(50_000, "gaussian", np.random.default_rng(0))
    observed = np.corrcoef(ndtri(u.to_numpy()).T)
    np.testing.assert_allclose(observed, model.correlation, atol=0.03)
    for copula in ("student", "grouped", "independent", "comonotonic"):
        u = model.uniforms(20_000, copula, np.random.default_rng(0))
        np.testing.assert_allclose(u.mean(), 0.5, atol=0.02)
        np.testing.assert_allclose((u < 0.1).mean(), 0.1, atol=0.01)


def test_median_scenario_is_neutral(model, company):
    middle = pd.DataFrame(np.full((1, len(model.factors)), 0.5), columns=model.factors)
    assert model._interest(middle)[0] == pytest.approx(0, abs=1e-6)
    values = company.life_values(Assumptions(), company.discounts)
    assert values.sum() == pytest.approx(company.life_value(Assumptions(), company.discounts)[0])


def test_simulation_is_reproducible(model, simulation):
    again = model.simulate(n=20000)
    np.testing.assert_array_equal(simulation.total, again.total)
    assert list(simulation.standalone.columns) == list(RISKS)


def test_dependence_raises_capital(model, simulation):
    independent = value_at_risk(model.simulate("independent", 20000).total)
    comonotonic = value_at_risk(model.simulate("comonotonic", 20000).total)
    assert independent < value_at_risk(simulation.total) < comonotonic


def test_allocation_adds_up(simulation):
    assert euler_allocation(simulation).sum() == pytest.approx(value_at_risk(simulation.total))


def test_risk_measures_on_a_known_law():
    losses = np.random.default_rng(2).standard_normal(400_000)
    low, high = quantile_interval(losses)
    assert low < 2.5758 < high
    assert tail_value_at_risk(losses) == pytest.approx(2.665, abs=0.02)

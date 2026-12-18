import numpy as np
import pytest

from capeco.life import Assumptions, Mortality, Product


def flat_mortality(force, years):
    return Mortality(np.full(years, force), np.zeros(years), np.ones(years), 1.0)


def product(kind, years=10, force=0.02, **options):
    values = {"amount": 100.0, "expense": 0.0, "expense_inflation": 0.0} | options
    return Product("test", kind, flat_mortality(force, years), term=years, **values)


def discounts(rate, years=10):
    return (1 + rate) ** -np.arange(1.0, years + 1)


def test_annuity_matches_closed_form():
    ratio = np.exp(-0.02) / 1.03
    expected = 100 * ratio * (1 - ratio**10) / (1 - ratio)
    value = product("annuity").value(Assumptions(), discounts(0.03))[0]
    assert value == pytest.approx(expected)


def test_savings_at_the_discount_rate_are_worth_the_account():
    contract = product("savings", rate=0.03, lapse=0.05)
    assert contract.value(Assumptions(), discounts(0.03))[0] == pytest.approx(100)
    # Un rachat anticipé ne change alors pas la valeur.
    assert contract.value(Assumptions(mass_lapse=0.4), discounts(0.03))[0] == pytest.approx(100)


def test_mass_lapse_hurts_when_the_guarantee_is_below_market():
    contract = product("savings", rate=0.01, lapse=0.05)
    central = contract.value(Assumptions(), discounts(0.03))[0]
    assert central < 100
    assert contract.value(Assumptions(mass_lapse=0.4), discounts(0.03))[0] > central


def test_vectorised_scenarios_match_single_ones():
    contract = product("term", lapse=0.05, premium=2.5, expense=0.3)
    trend, lapse = np.array([-1.0, 0.0, 2.0]), np.array([0.5, 1.0, 1.5])
    joint = contract.value(Assumptions(trend=trend, lapse=lapse), discounts(0.03))
    single = [
        contract.value(Assumptions(trend=t, lapse=w), discounts(0.03))[0]
        for t, w in zip(trend, lapse, strict=True)
    ]
    np.testing.assert_allclose(joint, single)


def test_run_off_starts_at_the_value_and_ends_at_zero():
    contract = product("annuity")
    curve = np.concatenate([discounts(0.03), np.full(5, 0.5)])
    path = contract.run_off(curve)
    assert path[0] == pytest.approx(contract.value(Assumptions(), curve)[0])
    assert path[11] == 0


def test_premium_loading(company):
    for item in company.products:
        if item.kind == "term":
            assert item.value(Assumptions(), company.discounts)[0] < 0

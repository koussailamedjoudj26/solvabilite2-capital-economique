import numpy as np
import pandas as pd
import pytest

from capeco.standard_formula import (
    LIFE_CORRELATION,
    MODULE_CORRELATION,
    SEGMENT_CORRELATION,
    StandardFormula,
    aggregate,
    decompose_review,
    spread_stress,
    symmetric_adjustment,
    type1_capital,
)


@pytest.mark.parametrize("matrix", [LIFE_CORRELATION, MODULE_CORRELATION, SEGMENT_CORRELATION])
def test_correlations_are_valid(matrix):
    np.testing.assert_array_equal(matrix, matrix.T)
    np.testing.assert_array_equal(np.diag(matrix), 1)
    assert np.linalg.eigvalsh(matrix).min() > 0


def test_aggregation_bounds():
    assert aggregate([3, 4], np.eye(2)) == pytest.approx(5)
    assert aggregate([3, 4], np.ones((2, 2))) == pytest.approx(7)


def test_spread_stress_by_duration():
    assert spread_stress(3, 4) == pytest.approx(0.10)
    assert spread_stress(3, 5) == pytest.approx(0.125)
    assert spread_stress(2, 8) == pytest.approx(0.091)
    assert spread_stress(1, 0.5) == pytest.approx(0.011)


def test_symmetric_adjustment():
    stable = pd.Series(np.full(40, 100.0))
    assert symmetric_adjustment(stable, 0.10) == pytest.approx(-0.04)
    crash = pd.Series([*np.full(39, 100.0), 40.0])
    assert symmetric_adjustment(crash, 0.10) == -0.10
    assert symmetric_adjustment(crash, 0.13) == -0.13


def test_single_counterparty():
    # Une seule exposition : les deux termes de la variance ont le même dénominateur.
    p = 0.0005
    deviation = 100 * np.sqrt(p * (1 - p) * ((1 - p) + 1.5) / (2.5 - p))
    assert type1_capital([(2, 100.0)]) == pytest.approx(3 * deviation)


def test_module_totals_are_consistent(company, equity_index):
    result = StandardFormula(company, equity_index).compute()
    assert result.bscr == pytest.approx(
        aggregate(list(result.modules.values()), MODULE_CORRELATION)
    )
    for name, items in result.submodules.items():
        assert max(items.values()) <= result.modules[name] <= sum(items.values())
    assert result.scr == pytest.approx(result.bscr + result.operational - result.tax_adjustment)


def test_balance_sheet_is_balanced(company, equity_index):
    result = StandardFormula(company, equity_index).compute()
    funded = sum(company.liabilities.values()) + result.risk_margin + result.own_funds
    assert funded == pytest.approx(sum(company.assets.values()))


def test_review_lowers_the_risk_margin(company, equity_index):
    current = StandardFormula(company, equity_index, "current").compute()
    review = StandardFormula(company, equity_index, "review").compute()
    assert review.risk_margin < 0.8 * current.risk_margin
    steps = decompose_review(company, equity_index)
    assert steps["scr"].iloc[0] == pytest.approx(current.scr)
    assert steps["scr"].iloc[-1] == pytest.approx(review.scr)

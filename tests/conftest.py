import numpy as np
import pandas as pd
import pytest

from capeco.calibration import Calibration, Marginal, RateComponents
from capeco.config import load_config
from capeco.portfolio import Company

FACTORS = ["rates_1", "rates_2", "equity", "corporate", "sovereign", "currency", "property"]


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture(scope="session")
def market_rates():
    return np.linspace(0.028, 0.037, 30)


@pytest.fixture(scope="session")
def company(config, market_rates):
    return Company(config, market_rates, 0.008)


@pytest.fixture(scope="session")
def equity_index():
    return pd.Series(np.linspace(95, 105, 40))


@pytest.fixture(scope="session")
def calibration(config):
    """Paramètres fixés à la main : les tests ne dépendent pas des données téléchargées."""
    loadings = np.stack([np.full(30, 30**-0.5), np.linspace(-1, 1, 30)])
    loadings[1] /= np.linalg.norm(loadings[1])
    components = RateComponents(loadings, np.array([0.9, 0.1]), pd.DataFrame())
    scales = [0.04, 0.012, 0.17, 0.006, 0.002, 0.09, 0.08]
    correlation = np.full((7, 7), 0.1) + 0.9 * np.eye(7)
    rows = [
        (name, kind, 1.0, 0.1, np.nan, 0.08)
        for name in config["company"]["non_life"]["lines"]
        for kind in ("premium", "reserve")
    ]
    columns = ["line", "kind", "volume", "standard", "own", "retained"]
    return Calibration(
        components,
        {name: Marginal(s, 8.0) for name, s in zip(FACTORS, scales, strict=True)},
        FACTORS,
        correlation,
        8.0,
        pd.Series(dtype=float),
        0.5,
        0.05,
        0.5,
        pd.DataFrame(),
        pd.DataFrame(rows, columns=columns),
        pd.DataFrame(),
    )

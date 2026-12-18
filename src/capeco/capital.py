"""Mesures de risque et allocation du capital."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from capeco.internal_model import RISKS, Simulation

LEVEL = 0.995


def value_at_risk(losses: np.ndarray, level: float = LEVEL) -> float:
    return float(np.quantile(losses, level))


def tail_value_at_risk(losses: np.ndarray, level: float = 0.99) -> float:
    """Perte moyenne au-delà du quantile ; 99 % est le niveau du test suisse de solvabilité."""
    return float(losses[losses >= np.quantile(losses, level)].mean())


def quantile_interval(
    losses: np.ndarray, level: float = LEVEL, confidence: float = 0.95
) -> tuple[float, float]:
    """Intervalle de confiance d'un quantile simulé, sans hypothèse sur la loi.

    Le nombre de simulations sous le vrai quantile suit une loi binomiale : les bornes sont donc
    deux statistiques d'ordre.
    """
    ordered, n = np.sort(losses), len(losses)
    tail = (1 - confidence) / 2
    low, high = stats.binom.ppf([tail, 1 - tail], n, level).astype(int)
    return float(ordered[max(low - 1, 0)]), float(ordered[min(high, n - 1)])


def euler_allocation(
    simulation: Simulation, level: float = LEVEL, width: float = 0.0025
) -> pd.Series:
    """Contribution de chaque risque au capital : perte moyenne sachant une perte totale proche.

    La moyenne porte sur les scénarios dont le rang est à moins de `width` du quantile. Elle est
    ensuite ramenée au capital, pour que la somme des contributions soit exacte.
    """
    near = _near_quantile(simulation.total, level, width)
    losses = simulation.standalone.assign(interaction=simulation.interaction)
    contributions = losses[near].mean()
    return contributions * value_at_risk(simulation.total, level) / contributions.sum()


def _near_quantile(total: np.ndarray, level: float, width: float) -> np.ndarray:
    ranks = (stats.rankdata(total) - 0.5) / len(total)
    return np.abs(ranks - level) <= width


def typical_scenario(
    simulation: Simulation, level: float = LEVEL, width: float = 0.0025
) -> pd.Series:
    """Chocs économiques moyens des scénarios dont la perte est proche du capital."""
    return simulation.shocks[_near_quantile(simulation.total, level, width)].mean()


def summary(simulation: Simulation, level: float = LEVEL) -> pd.DataFrame:
    """Capital isolé et contribution de chaque risque."""
    alone = simulation.standalone.apply(value_at_risk, level=level)
    contribution = euler_allocation(simulation, level)
    table = pd.DataFrame({"standalone": alone, "contribution": contribution})
    table["module"] = table.index.map(RISKS).fillna("interaction")
    return table.rename_axis("risk").reset_index()


def module_capital(simulation: Simulation, level: float = LEVEL) -> pd.Series:
    """Capital de chaque module, diversifié à l'intérieur du module seulement."""
    return simulation.modules().apply(value_at_risk, level=level)

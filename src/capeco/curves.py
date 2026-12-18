"""Courbe des taux sans risque : extrapolation et chocs réglementaires."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HORIZON = 80


def discount_factors(rates: np.ndarray) -> np.ndarray:
    """Facteurs d'actualisation aux échéances 1, 2, ... pour des taux annuels (..., échéance)."""
    return (1 + rates) ** -np.arange(1, rates.shape[-1] + 1)


def spot_rates(discounts: np.ndarray) -> np.ndarray:
    """Taux annuels associés à des facteurs d'actualisation (..., échéance)."""
    return discounts ** (-1 / np.arange(1, discounts.shape[-1] + 1)) - 1


def _wilson(t: np.ndarray, u: np.ndarray, omega: float, alpha: float) -> np.ndarray:
    """Fonction de Wilson, de forme (len(t), len(u))."""
    t, u = t[:, None].astype(float), u[None, :].astype(float)
    low, high = np.minimum(t, u), np.maximum(t, u)
    kernel = alpha * low - np.exp(-alpha * high) * np.sinh(alpha * low)
    return np.exp(-omega * (t + u)) * kernel


@dataclass(frozen=True)
class SmithWilson:
    """Extrapolation de Smith-Wilson vers le taux à terme ultime (méthode en vigueur en 2026).

    À échéances fixes, les facteurs extrapolés dépendent linéairement des facteurs observés.
    La matrice `weights` est donc calculée une fois, puis appliquée à toutes les simulations.
    """

    ufr: float
    last_liquid: int
    convergence: int
    alpha: float
    base: np.ndarray
    weights: np.ndarray

    @classmethod
    def build(cls, ufr: float, last_liquid: int, convergence: int, alpha: float) -> SmithWilson:
        omega = np.log(1 + ufr)
        liquid, all_terms = np.arange(1, last_liquid + 1), np.arange(1, HORIZON + 1)
        kernel = _wilson(liquid, liquid, omega, alpha)
        weights = np.linalg.solve(kernel, _wilson(all_terms, liquid, omega, alpha).T).T
        return cls(ufr, last_liquid, convergence, alpha, np.exp(-omega * all_terms), weights)

    @classmethod
    def calibrate(
        cls, rates: np.ndarray, ufr: float, last_liquid: int, convergence: int
    ) -> SmithWilson:
        """Plus petite vitesse alpha (au moins 0,05) qui amène le taux à terme à 1 pb du UFR."""

        def gap(alpha: float) -> float:
            model = cls.build(ufr, last_liquid, convergence, alpha)
            discounts = model.discounts(rates)
            end = last_liquid + convergence
            forward = np.log(discounts[end - 1] / discounts[end])
            return abs(forward - np.log(1 + ufr)) - 1e-4

        low, high = 0.05, 1.0
        if gap(low) <= 0:
            return cls.build(ufr, last_liquid, convergence, low)
        while high - low > 1e-6:
            middle = (low + high) / 2
            low, high = (middle, high) if gap(middle) > 0 else (low, middle)
        return cls.build(ufr, last_liquid, convergence, high)

    def discounts(self, rates: np.ndarray) -> np.ndarray:
        """Facteurs d'actualisation (..., HORIZON) à partir des taux liquides."""
        observed = discount_factors(rates[..., : self.last_liquid])
        return self.base + (observed - self.base[: self.last_liquid]) @ self.weights.T

    def rates(self, rates: np.ndarray) -> np.ndarray:
        return spot_rates(self.discounts(rates))


def alternative_rates(
    rates: np.ndarray, ufr: float, smoothing_point: int = 20, speed: float = 0.11, start: int = 15
) -> np.ndarray:
    """Extrapolation applicable à partir du 30 janvier 2027 (article 46 révisé).

    Simplification : le dernier taux à terme liquide est le taux à terme entre `start` et le
    premier point de lissage, sans les transactions de swaps au-delà de ce point.
    """
    liquid = rates[:smoothing_point]
    discounts = discount_factors(liquid)
    span = smoothing_point - start
    last_forward = np.log(discounts[start - 1] / discounts[smoothing_point - 1]) / span
    return _extend(liquid, last_forward, ufr, speed)


def _extend(liquid: np.ndarray, last_forward: float, ufr: float, speed: float) -> np.ndarray:
    point = len(liquid)
    h = np.arange(1, HORIZON - point + 1)
    limit = np.log(1 + ufr)
    forward = limit + (last_forward - limit) * -np.expm1(-speed * h) / (speed * h)
    beyond = ((1 + liquid[-1]) ** point * np.exp(h * forward)) ** (1 / (point + h)) - 1
    return np.concatenate([liquid, beyond])


# Articles 166 et 167 du règlement délégué 2015/35 : chocs relatifs aux échéances 1 à 20 ans.
CURRENT_UP = [70, 70, 64, 59, 55, 52, 49, 47, 44, 42, 39, 37, 35, 34, 33, 31, 30, 29, 27, 26]
CURRENT_DOWN = [75, 65, 56, 50, 46, 42, 39, 36, 33, 31, 30, 29, 28, 28, 27, 28, 28, 28, 29, 29]

# Règlement délégué 2026/269 : chocs relatifs et additifs aux échéances 1 à 20 ans.
REVIEW_UP = [61, 53, 49, 46, 45, 41, 37, 34, 32, 30, 30, 30, 30, 29, 28, 28, 27, 26, 26, 25]
REVIEW_UP_ADD = [
    *[2.14, 1.86, 1.72, 1.61, 1.58, 1.44, 1.30, 1.19, 1.12, 1.05],
    *[1.05, 1.05, 1.05, 1.02, 0.98, 0.98, 0.95, 0.91, 0.91, 0.88],
]
REVIEW_DOWN = [58, 51, 44, 40, 40, 38, 37, 38, 39, 40, 41, 42, 43, 44, 45, 47, 48, 49, 49, 50]
REVIEW_DOWN_ADD = [
    *[1.16, 0.99, 0.83, 0.74, 0.71, 0.67, 0.63, 0.62, 0.61, 0.61],
    *[0.60, 0.60, 0.59, 0.58, 0.57, 0.56, 0.55, 0.54, 0.52, 0.50],
]


def current_shocks(rates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Courbes après hausse et baisse, selon les règles applicables jusqu'au 29 janvier 2027."""
    terms = np.arange(1, len(rates) + 1)
    nodes = np.append(np.arange(1, 21), 90)
    up = np.interp(terms, nodes, np.append(CURRENT_UP, 20)) / 100
    down = np.interp(terms, nodes, np.append(CURRENT_DOWN, 20)) / 100
    return rates + np.maximum(rates * up, 0.01), rates - np.maximum(rates, 0) * down


def review_shocks(rates: np.ndarray, ufr: float) -> tuple[np.ndarray, np.ndarray]:
    """Courbes après hausse et baisse, selon les règles applicables au 30 janvier 2027."""
    liquid = rates[:20]
    terms = np.arange(1, 21)
    up = liquid * (1 + np.array(REVIEW_UP) / 100) + np.array(REVIEW_UP_ADD) / 100
    down = liquid * (1 - np.array(REVIEW_DOWN) / 100) - np.array(REVIEW_DOWN_ADD) / 100
    floor = np.interp(terms, [7, 20], [-0.0125, -0.00893])
    down = np.maximum(down, floor)
    return alternative_rates(up, ufr + 0.0015), alternative_rates(down, ufr - 0.0015)

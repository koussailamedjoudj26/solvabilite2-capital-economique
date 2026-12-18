"""Engagements vie : rentes, temporaires décès et épargne à taux garanti.

Toutes les fonctions acceptent des hypothèses simulées : la première dimension des tableaux est
la simulation, la seconde le temps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LAST_AGE = 120
# Projection de l'indice de Lee-Carter : dernière année observée et paramètres par sexe,
# estimés dans le projet mortalite-longevite-ml (fenêtre de 15 ans, hors 2020-2022).
LAST_YEAR = 2024
INDEX = {
    "F": {"drift": -0.72369742, "volatility": 1.37731421, "span": 14},
    "M": {"drift": -1.26059966, "volatility": 1.34989040, "span": 14},
}


def close_table(rates: np.ndarray) -> np.ndarray:
    """Prolonge des taux (âge 0-89, année) jusqu'à 120 ans selon le modèle de Kannisto."""
    ages = np.arange(75, 90)
    observed = np.clip(rates[75:], 1e-9, 1 - 1e-9)
    logit = np.log(observed / (1 - observed))
    centered = ages - ages.mean()
    slope = np.maximum(centered @ logit / (centered**2).sum(), 0)
    old = np.arange(90, LAST_AGE + 1) - ages.mean()
    extended = logit.mean(axis=0) + old[:, None] * slope
    return np.concatenate([rates, 1 / (1 + np.exp(-extended))])


@dataclass(frozen=True)
class Mortality:
    """Taux de génération d'une tête et sensibilité de leur logarithme à l'indice k."""

    rates: np.ndarray
    sensitivity: np.ndarray
    # Effet d'une révision d'un an : choc de niveau, puis dérive réestimée.
    revision: np.ndarray
    deviation: float

    @classmethod
    def project(cls, table: pd.DataFrame, sex: str, age: int, start: int) -> Mortality:
        """Mortalité suivie à partir de l'année `start` par une tête d'âge `age`."""
        rows = table[table["sexe"] == sex]
        level, slope = rows["log_taux_2024"].to_numpy(), rows["b"].to_numpy()
        index = INDEX[sex]
        horizon = LAST_AGE - age + 1
        steps = np.arange(horizon)
        k = index["drift"] * (start - LAST_YEAR + steps)

        def cohort(shift: float) -> np.ndarray:
            closed = close_table(np.exp(level[:, None] + slope[:, None] * (k + shift)))
            return closed[age + steps, steps]

        sensitivity = np.log(cohort(0.01) / cohort(-0.01)) / 0.02
        deviation = index["volatility"] * np.sqrt(1 + 1 / index["span"])
        revision = 1 + steps / (index["span"] + 1)
        return cls(cohort(0.0), sensitivity, revision, deviation)

    def simulate(self, trend: Any, level: Any, excess: Any) -> np.ndarray:
        """Probabilités annuelles de décès, de forme (simulation, durée).

        `trend` est le choc réduit sur l'indice k (négatif : la mortalité baisse), `level` un
        multiplicateur permanent et `excess` un supplément de taux la première année.
        """
        trend, level, excess = (_column(x) for x in (trend, level, excess))
        shift = self.sensitivity * self.revision * self.deviation * trend
        rates = self.rates * np.exp(shift) * level
        rates = np.broadcast_to(rates, (max(len(rates), len(excess)), rates.shape[1])).copy()
        rates[:, :1] += excess
        return -np.expm1(-rates)


def _column(value: Any) -> np.ndarray:
    """Met un scalaire ou un vecteur de simulations sous la forme (simulation, 1)."""
    return np.asarray(value, dtype=float).reshape(-1, 1)


@dataclass(frozen=True)
class Assumptions:
    """Hypothèses techniques ; les valeurs par défaut sont celles de la meilleure estimation."""

    trend: Any = 0.0
    level: Any = 1.0
    excess: Any = 0.0
    lapse: Any = 1.0
    mass_lapse: Any = 0.0
    expense: Any = 1.0
    inflation: Any = 0.0


@dataclass(frozen=True)
class Product:
    """Groupe de contrats homogènes. `amount` : rente annuelle, capital assuré ou épargne."""

    name: str
    kind: str
    mortality: Mortality
    amount: float
    expense: float
    expense_inflation: float
    term: int
    lapse: float = 0.0
    rate: float = 0.0
    premium: float = field(default=0.0)

    def cash_flows(self, a: Assumptions) -> np.ndarray:
        """Flux nets sortants aux dates 0, 1, ..., term, de forme (simulation, term + 1).

        Les rachats massifs sont payés à la date 0.
        """
        n = self.term
        death = self.mortality.simulate(a.trend, a.level, a.excess)[:, :n]
        lapse = np.clip(self.lapse * _column(a.lapse), 0, 1) * np.ones(n)
        lapse[:, -1] = 0  # au terme, les contrats restants arrivent à échéance
        stay = (1 - death) * (1 - lapse)
        mass = _column(a.mass_lapse) if self.lapse else np.zeros((1, 1))
        size = (max(len(stay), len(mass), len(_column(a.expense)), len(_column(a.inflation))), n)
        after = np.cumprod(np.broadcast_to(stay, size), axis=1) * (1 - mass)
        before = np.concatenate([np.broadcast_to(1 - mass, (size[0], 1)), after[:, :-1]], axis=1)

        growth = 1 + self.expense_inflation + _column(a.inflation)
        costs = self.expense * _column(a.expense) * growth ** np.arange(1, n + 1) * before
        end, start = costs, np.zeros(size)
        initial = np.zeros((size[0], 1))
        if self.kind == "annuity":
            end = end + self.amount * after
        elif self.kind == "term":
            end = end + self.amount * before * death
            start = -self.premium * before
        elif self.kind == "savings":
            account = self.amount * (1 + self.rate) ** np.arange(1, n + 1)
            end = end + account * (before - after)
            end[:, -1] += account[-1] * after[:, -1]
            initial = initial + self.amount * mass
        else:
            raise ValueError(f"Produit inconnu : {self.kind}")
        flows = np.concatenate([initial, end], axis=1)
        flows[:, :-1] += start
        return flows

    def value(self, a: Assumptions, discounts: np.ndarray) -> np.ndarray:
        """Meilleure estimation, pour des facteurs d'actualisation (simulation, échéance)."""
        flows = self.cash_flows(a)
        discounts = np.atleast_2d(discounts)[:, : self.term]
        return flows[:, 0] + (flows[:, 1:] * discounts).sum(axis=1)

    def run_off(self, discounts: np.ndarray) -> np.ndarray:
        """Meilleure estimation restante aux dates 0, 1, ..., HORIZON selon les taux à terme."""
        flows = self.cash_flows(Assumptions())[0]
        full = np.concatenate([[1.0], discounts])
        present = np.zeros(len(full))
        present[: self.term + 1] = flows * full[: self.term + 1]
        return np.cumsum(present[::-1])[::-1] / full


def build_products(
    options: dict[str, Any], folder: Path, start: int, discounts: np.ndarray
) -> list[Product]:
    """Construit les produits et tarife les temporaires décès avec leur chargement."""
    table = pd.read_csv(folder / "lee_carter_fr.csv")
    products = []
    for item in options["products"]:
        mortality = Mortality.project(table, item["sex"], item["age"], start)
        common = {
            "name": item["name"],
            "kind": item["kind"],
            "mortality": mortality,
            "amount": item["amount"],
            "expense": item["expense"],
            "expense_inflation": options["expense_inflation"],
            "term": item.get("term", len(mortality.rates)),
            "lapse": item.get("lapse", 0.0),
            "rate": item.get("rate", 0.0),
        }
        premium = 0.0
        if item["kind"] == "term":
            benefits = Product(**common | {"expense": 0.0}).value(Assumptions(), discounts)[0]
            unit = Product(**common | {"amount": 0.0, "expense": 0.0}, premium=1.0)
            premium = (1 + item["loading"]) * benefits / -unit.value(Assumptions(), discounts)[0]
        products.append(Product(**common, premium=premium))
    return products

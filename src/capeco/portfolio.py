"""Bilan de l'assureur fictif et réévaluation sous scénarios."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

from capeco.config import resolve_path
from capeco.curves import SmithWilson, discount_factors
from capeco.life import Assumptions, Product, build_products


@dataclass(frozen=True)
class BondBook:
    """Obligations d'une même classe, achetées au pair."""

    name: str
    quality: int | None
    spread: float
    maturities: np.ndarray
    amounts: np.ndarray
    durations: np.ndarray
    # Valeur actuelle de chaque flux annuel, toutes lignes confondues
    present_values: np.ndarray

    @classmethod
    def build(cls, name: str, options: dict[str, Any], rates: np.ndarray, spread: float):
        """`rates` est la courbe de marché, sur toutes les échéances des obligations."""
        maturities = np.array(list(options["amounts"]))
        amounts = np.array(list(options["amounts"].values()), dtype=float)
        terms = np.arange(1, len(rates) + 1)
        discounts = (1 + rates + spread) ** -terms
        total = np.zeros(len(rates))
        durations = []
        for maturity, amount in zip(maturities, amounts, strict=True):
            coupon = (1 - discounts[maturity - 1]) / discounts[:maturity].sum()
            flows = np.where(terms <= maturity, coupon, 0.0)
            flows[maturity - 1] += 1
            present = flows * discounts
            total += amount * present
            durations.append((present * terms).sum() / (1 + coupon))
        return cls(
            name, options["quality"], spread, maturities, amounts, np.array(durations), total
        )

    @property
    def value(self) -> float:
        return float(self.amounts.sum())

    def revalue(self, ratio: np.ndarray, spread_change: Any = 0.0) -> np.ndarray:
        """Valeur après déformation des facteurs d'actualisation et variation de marge."""
        terms = np.arange(1, len(self.present_values) + 1)
        change = np.asarray(spread_change, dtype=float).reshape(-1, 1)
        stressed = np.atleast_2d(ratio)[:, : len(terms)] * np.exp(-change * terms)
        return stressed @ self.present_values


@dataclass(frozen=True)
class Line:
    """Branche non-vie : primes et provisions nettes de réassurance."""

    name: str
    segment: int
    premium: float
    reserve: float
    pattern: np.ndarray

    def weights(self, discounts: np.ndarray) -> np.ndarray:
        """Facteurs d'actualisation en milieu d'année, de forme (..., durée)."""
        n = len(self.pattern)
        previous = np.concatenate([np.ones_like(discounts[..., :1]), discounts[..., : n - 1]], -1)
        return np.sqrt(previous * discounts[..., :n])

    def best_estimate(self, discounts: np.ndarray) -> np.ndarray:
        return self.reserve * (self.weights(discounts) @ self.pattern)

    def run_off(self, discounts: np.ndarray) -> np.ndarray:
        """Provision restante aux dates 0, 1, ..., actualisée avec les taux à terme."""
        full = np.concatenate([[1.0], discounts])
        present = np.zeros(len(full))
        present[: len(self.pattern)] = self.reserve * self.pattern * self.weights(discounts)
        return np.cumsum(present[::-1])[::-1] / full


class Company:
    """Bilan économique à la date d'évaluation."""

    def __init__(self, config: dict[str, Any], market_rates: np.ndarray, sovereign_spread: float):
        self.options = config["company"]
        self.config = config
        self.market_rates = np.asarray(market_rates, dtype=float)
        curve = config["curve"]
        self.extrapolation = SmithWilson.calibrate(
            self.market_rates,
            curve["ufr"],
            curve["last_liquid_point"],
            curve["convergence_period"],
        )
        self.discounts = self.extrapolation.discounts(self.market_rates)
        self.rates = self.extrapolation.rates(self.market_rates)
        self.bonds = {
            name: BondBook.build(
                name,
                item,
                self.market_rates,
                sovereign_spread if item["spread"] is None else item["spread"],
            )
            for name, item in self.options["bonds"].items()
        }
        self.lines = {
            name: Line(name, o["segment"], o["premium"], o["reserve"], np.array(o["pattern"]))
            for name, o in self.options["non_life"]["lines"].items()
        }
        start = pd.Timestamp(str(config["valuation_date"])).year + 1
        self.products: list[Product] = build_products(
            self.options["life"], resolve_path(config, "reference"), start, self.discounts
        )

    @classmethod
    def from_market(cls, config: dict[str, Any], curve: pd.DataFrame, market: pd.DataFrame):
        """Bilan évalué avec la dernière courbe et la dernière marge de la dette française."""
        return cls(config, curve.iloc[-1].to_numpy(), market["sovereign"].dropna().iloc[-1])

    # ------------------------------------------------------------------ Actifs

    @property
    def bond_value(self) -> float:
        return sum(book.value for book in self.bonds.values())

    @property
    def recoverables(self) -> float:
        return sum(r["amount"] for r in self.options["reinsurance"]["recoverables"])

    @cached_property
    def assets(self) -> dict[str, float]:
        """Actifs en valeur de marché."""
        o = self.options
        books = {name: book.value for name, book in self.bonds.items()}
        return books | {
            "equity_type1": o["equity_type1"],
            "equity_type2": o["equity_type2"],
            "property": o["property"],
            "cash": sum(bank["amount"] for bank in o["cash"]),
            "recoverables": self.recoverables,
            "receivables": o["receivables"],
        }

    def market_ratio(self, rates: np.ndarray) -> np.ndarray:
        """Rapport entre facteurs d'actualisation choqués et centraux, sur la courbe de marché."""
        return discount_factors(rates) / discount_factors(self.market_rates)

    # ----------------------------------------------------------------- Passifs

    def life_value(self, a: Assumptions, discounts: np.ndarray) -> np.ndarray:
        return sum(product.value(a, discounts) for product in self.products)

    def life_values(self, a: Assumptions, discounts: np.ndarray) -> np.ndarray:
        """Meilleure estimation de chaque produit, pour un seul scénario."""
        return np.array([product.value(a, discounts)[0] for product in self.products])

    def non_life_value(self, discounts: np.ndarray) -> np.ndarray:
        """Provisions pour sinistres nettes de réassurance."""
        return sum(line.best_estimate(discounts) for line in self.lines.values())

    @cached_property
    def liabilities(self) -> dict[str, float]:
        """Meilleures estimations brutes de réassurance et autres passifs, hors marge de risque."""
        kinds = {"annuity": "annuities", "term": "term_assurance", "savings": "savings"}
        values = dict.fromkeys(kinds.values(), 0.0)
        for product in self.products:
            values[kinds[product.kind]] += product.value(Assumptions(), self.discounts)[0]
        return values | {
            "non_life": float(self.non_life_value(self.discounts)) + self.recoverables,
            "other": self.options["other_liabilities"],
            "deferred_tax": self.options["deferred_tax_liability"],
        }

    @property
    def net_assets(self) -> float:
        """Actif net avant marge de risque."""
        return sum(self.assets.values()) - sum(self.liabilities.values())

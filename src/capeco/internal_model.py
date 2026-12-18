"""Modèle interne : simulation jointe des risques et réévaluation complète du bilan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import special

from capeco.calibration import Calibration, nearest_correlation
from capeco.life import Assumptions
from capeco.portfolio import Company
from capeco.reinsurance import Programme
from capeco.standard_formula import DEFAULT_PROBABILITY, SEGMENT_CORRELATION, SEGMENTS

# Risques élémentaires, regroupés par module.
RISKS = {
    "interest": "market",
    "equity": "market",
    "property": "market",
    "corporate_spread": "market",
    "sovereign_spread": "market",
    "currency": "market",
    "mortality": "life",
    "lapse": "life",
    "expense": "life",
    "pandemic": "life",
    "premium": "non_life",
    "reserve": "non_life",
    "catastrophe": "non_life",
    "counterparty": "counterparty",
}
LIFE_FACTORS = ["mortality_trend", "mortality_level", "lapse", "expense"]
COPULAS = ("grouped", "gaussian", "student", "independent", "comonotonic")


@dataclass(frozen=True)
class Simulation:
    """Pertes simulées, en millions d'euros : total et risques pris séparément."""

    total: np.ndarray
    standalone: pd.DataFrame
    # Principaux chocs économiques de chaque scénario, pour décrire les pertes extrêmes
    shocks: pd.DataFrame

    @property
    def interaction(self) -> np.ndarray:
        """Effet des chocs simultanés, absent d'une somme de pertes isolées."""
        return self.total - self.standalone.to_numpy().sum(axis=1)

    def modules(self) -> pd.DataFrame:
        return self.standalone.T.groupby(RISKS, sort=False).sum().T


def annual_maximum_tail(return_10: float, return_200: float, threshold: float) -> tuple:
    """Fréquence et indice de Pareto qui respectent deux périodes de retour.

    Le nombre d'événements au-dessus du seuil suit une loi de Poisson et leur montant une loi de
    Pareto : P(maximum annuel > x) = 1 - exp(-fréquence × (x / seuil)^-indice).
    """
    rare, frequent = -np.log(1 - 1 / 200), -np.log(1 - 1 / 10)
    index = np.log(frequent / rare) / np.log(return_200 / return_10)
    return float(frequent * (return_10 / threshold) ** index), float(index)


class InternalModel:
    """Distribution de la perte de fonds propres à un an."""

    def __init__(self, company: Company, calibration: Calibration, **changes: Any):
        """`changes` remplace des paramètres de la section `internal` (analyses de sensibilité)."""
        self.company = company
        self.calibration = calibration
        self.options = company.config["internal"] | changes
        self.programme = Programme.from_options(company.options["reinsurance"])
        self.lines = list(company.lines.values())
        self.factors = (
            calibration.market_factors
            + LIFE_FACTORS
            + [f"premium_{line.name}" for line in self.lines]
            + [f"reserve_{line.name}" for line in self.lines]
        )
        self.correlation = self._correlation()
        self.degrees = self.options.get("copula_degrees", calibration.degrees)
        table = calibration.deviations.set_index(["kind", "line"])
        column = self.options.get("deviations", "retained")
        # Écart-type du logarithme d'une loi log-normale de moyenne 1
        self.deviations = np.sqrt(np.log1p(table[column].fillna(table["standard"]) ** 2))

    def _correlation(self) -> np.ndarray:
        """Bloc de marché estimé, autres dépendances fixées par jugement ou par l'annexe IV."""
        o = self.options["correlations"]
        size, market = len(self.factors), len(self.calibration.market_factors)
        matrix = pd.DataFrame(np.eye(size), self.factors, self.factors)
        matrix.iloc[:market, :market] = self.calibration.market_correlation

        def link(a: str, b: str, value: float) -> None:
            matrix.loc[a, b] = matrix.loc[b, a] = value

        link("rates_1", "lapse", o["rates_lapse"])
        link("rates_1", "expense", o["rates_expense"])
        positions = [SEGMENTS.index(line.segment) for line in self.lines]
        between = SEGMENT_CORRELATION[np.ix_(positions, positions)]
        for i, first in enumerate(self.lines):
            link("rates_1", f"reserve_{first.name}", o["rates_reserve"])
            for j, second in enumerate(self.lines):
                for kind in ("premium", "reserve"):
                    matrix.loc[f"{kind}_{first.name}", f"{kind}_{second.name}"] = between[i, j]
                cross = o["same_line_premium_reserve"] * between[i, j]
                link(f"premium_{first.name}", f"reserve_{second.name}", cross)
        return nearest_correlation(matrix.to_numpy())

    # ------------------------------------------------------------- Dépendances

    def uniforms(self, n: int, copula: str, rng: np.random.Generator) -> pd.DataFrame:
        """Rangs simulés des facteurs.

        - `grouped` : Student sur les facteurs de marché, gaussienne pour les autres ;
        - `student` : mêmes degrés de liberté et même choc commun pour tous les facteurs ;
        - `comonotonic` : tous les facteurs défavorables en même temps.
        """
        size, market = len(self.factors), len(self.calibration.market_factors)
        if copula not in COPULAS:
            raise ValueError(f"Copule inconnue : {copula}")
        if copula == "comonotonic":
            u = rng.random((n, 1))
            return pd.DataFrame(np.where(self._adverse() > 0, u, 1 - u), columns=self.factors)
        normal = rng.standard_normal((n, size))
        if copula != "independent":
            normal = normal @ np.linalg.cholesky(self.correlation).T
        result = special.ndtr(normal)
        if copula in ("grouped", "student") and np.isfinite(self.degrees):
            mixing = np.sqrt(self.degrees / rng.chisquare(self.degrees, (n, 1)))
            columns = market if copula == "grouped" else size
            result[:, :columns] = special.stdtr(self.degrees, normal[:, :columns] * mixing)
        return pd.DataFrame(np.clip(result, 1e-12, 1 - 1e-12), columns=self.factors)

    def _adverse(self) -> np.ndarray:
        """Sens défavorable de chaque facteur : +1 si la perte augmente avec lui."""
        signs = pd.Series(1.0, self.factors)
        signs[["equity", "property", "currency", "mortality_trend", "mortality_level"]] = -1
        base = pd.DataFrame(np.full((1, len(self.factors)), 0.5), columns=self.factors)
        for name in [f for f in self.factors if f.startswith("rates_")]:
            high, low = base.copy(), base.copy()
            high[name], low[name] = 0.9, 0.1
            signs[name] = np.sign(self._interest(high)[0] - self._interest(low)[0]) or 1.0
        return signs.to_numpy()

    # ------------------------------------------------------------------- Chocs

    def _quantile(self, u: pd.DataFrame, name: str) -> np.ndarray:
        return self.calibration.marginals[name].quantile(u[name].to_numpy())

    def _curve(self, u: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Déformation de la courbe de marché et facteurs d'actualisation des engagements."""
        loadings = self.calibration.components.loadings
        scores = [self._quantile(u, f"rates_{i + 1}") for i in range(len(loadings))]
        rates = self.company.market_rates + np.stack(scores, axis=1) @ loadings
        rates = np.maximum(rates, self.options["rate_floor"])
        return self.company.market_ratio(rates), self.company.extrapolation.discounts(rates)

    def _bonds(self, ratio: np.ndarray, sovereign: Any, corporate: Any) -> np.ndarray:
        """Variation de valeur des obligations."""
        beta = self.calibration.corporate_beta
        # Sensibilité à la marge BBB, interpolée entre AAA et BBB selon l'échelon.
        sensitivity = {1: beta + (1 - beta) / 3, 2: beta + 2 * (1 - beta) / 3, 3: 1.0}
        change = 0.0
        for book in self.company.bonds.values():
            if book.quality is not None:
                spread = np.asarray(corporate) * sensitivity[book.quality]
            else:
                spread = np.asarray(sovereign) if book.spread > 0 else 0.0
            change = change + book.revalue(ratio, spread) - book.value
        return change

    def _interest(self, u: pd.DataFrame) -> np.ndarray:
        ratio, discounts = self._curve(u)
        change = self.company.life_value(Assumptions(), discounts)
        change = change + self.company.non_life_value(discounts) - self.base_liabilities
        return change - self._bonds(ratio, 0.0, 0.0)

    def replay(self, curve: pd.DataFrame, market: pd.DataFrame) -> pd.Series:
        """Perte de marché du bilan actuel si chaque année passée se reproduisait.

        Les variations observées sur douze mois sont appliquées telles quelles, sans loi ni
        copule. L'immobilier est exclu, faute d'indice réactif.
        """
        rates = curve.diff(12)
        others = market[["sovereign", "corporate"]].diff(12)
        others = others.join(market[["equity", "currency"]].pct_change(12, fill_method=None))
        joint = rates.join(others).dropna()
        stressed = self.company.market_rates + joint[curve.columns].to_numpy()
        ratio = self.company.market_ratio(stressed)
        discounts = self.company.extrapolation.discounts(stressed)
        loss = self.company.life_value(Assumptions(), discounts)
        loss = loss + self.company.non_life_value(discounts) - self.base_liabilities
        loss = loss - self._bonds(ratio, joint["sovereign"], joint["corporate"])
        o, beta = self.company.options, self.options["equity_type2_beta"]
        exposure = o["equity_type1"] + beta * o["equity_type2"]
        loss = loss - exposure * joint["equity"] - o["equity_usd"] * joint["currency"]
        return pd.Series(loss.to_numpy(), joint.index, name="loss")

    @property
    def base_liabilities(self) -> float:
        company = self.company
        life = company.life_value(Assumptions(), company.discounts)[0]
        return float(life + company.non_life_value(company.discounts))

    def _life_shocks(self, u: pd.DataFrame, rng: np.random.Generator) -> dict[str, dict]:
        o, n = self.options["life"], len(u)
        normal = {name: special.ndtri(u[name].to_numpy()) for name in LIFE_FACTORS}
        mass, pandemic = o["mass_lapse"], o["pandemic"]
        occurs = rng.random(n) < mass["probability"]
        outbreak = rng.random(n) < pandemic["probability"]
        return {
            "mortality": {
                "trend": normal["mortality_trend"],
                "level": np.exp(o["mortality_level"] * normal["mortality_level"]),
            },
            "lapse": {
                "lapse": np.exp(o["lapse_level"] * normal["lapse"]),
                "mass_lapse": occurs * rng.beta(mass["alpha"], mass["beta"], n),
            },
            "expense": {
                "expense": np.exp(o["expense_level"] * normal["expense"]),
                "inflation": o["expense_inflation"] * normal["expense"],
            },
            "pandemic": {"excess": outbreak * rng.exponential(pandemic["mean_excess"], n)},
        }

    def _events(self, name: str, n: int, rng: np.random.Generator) -> tuple:
        """Simulation et montant de chaque événement naturel."""
        o = self.options["catastrophe"][name]
        frequency, index = annual_maximum_tail(o["return_10"], o["return_200"], o["threshold"])
        counts = rng.poisson(frequency, n)
        sizes = o["threshold"] * rng.random(counts.sum()) ** (-1 / index)
        sizes = np.minimum(sizes, o["event_limit"])
        return np.repeat(np.arange(n), counts), sizes

    def _catastrophe(self, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Pertes annuelles nettes et montants cédés aux réassureurs."""
        year, size = self._events("storm", n, rng)
        net_storm = np.bincount(year, self.programme.storm(size), n)
        ceded_storm = np.bincount(year, size, n) - net_storm
        year, size = self._events("natcat", n, rng)
        gross = np.bincount(year, size, n)
        net = self.programme.natcat(gross)
        return {"net": net_storm + net, "other": ceded_storm, "natcat": gross - net}

    def _counterparty(
        self, u: pd.DataFrame, ceded: dict[str, np.ndarray], rng: np.random.Generator
    ) -> np.ndarray:
        """Défauts des banques et des réassureurs, plus probables quand les actions baissent."""
        o, rho = self.company.options, self.options["counterparty_correlation"]
        common = -special.ndtri(u["equity"].to_numpy())
        n = len(u)
        loss = o["receivables"] * self.options["receivables_deviation"] * rng.standard_normal(n)

        def default(quality: int) -> np.ndarray:
            latent = np.sqrt(rho) * common + np.sqrt(1 - rho) * rng.standard_normal(n)
            return latent > -special.ndtri(DEFAULT_PROBABILITY[quality])

        for bank in o["cash"]:
            loss += bank["amount"] * default(bank["quality"])
        for item in o["reinsurance"]["recoverables"]:
            due = item["amount"] + item["natcat"] * ceded["natcat"] + item["other"] * ceded["other"]
            loss += 0.5 * due * default(item["quality"])
        return loss

    # -------------------------------------------------------------- Simulation

    def _losses(self, n: int, copula: str, rng: np.random.Generator) -> pd.DataFrame:
        company, o = self.company, self.company.options
        u = self.uniforms(n, copula, rng)
        flat, base = np.ones((1, len(company.market_rates))), company.discounts
        base_life = company.life_value(Assumptions(), base)
        losses = {}

        # Actifs
        ratio, discounts = self._curve(u)
        sovereign, corporate = self._quantile(u, "sovereign"), self._quantile(u, "corporate")
        losses["interest"] = self._interest(u)
        index = np.expm1(self._quantile(u, "equity"))
        currency = np.expm1(self._quantile(u, "currency"))
        type2 = np.maximum(self.options["equity_type2_beta"] * index, -1)
        losses["equity"] = -(o["equity_type1"] * index + o["equity_type2"] * type2)
        losses["currency"] = -o["equity_usd"] * currency
        losses["property"] = -o["property"] * np.expm1(self._quantile(u, "property"))
        losses["corporate_spread"] = -self._bonds(flat, 0.0, corporate)
        losses["sovereign_spread"] = -self._bonds(flat, sovereign, 0.0)

        # Vie : chaque risque seul, puis tous ensemble avec la courbe simulée
        shocks = self._life_shocks(u, rng)
        for name, shock in shocks.items():
            losses[name] = company.life_value(Assumptions(**shock), base) - base_life
        everything = {key: value for shock in shocks.values() for key, value in shock.items()}
        life_change = company.life_value(Assumptions(**everything), discounts) - base_life

        # Non-vie : lois log-normales de moyenne 1
        losses["premium"], losses["reserve"] = np.zeros(n), np.zeros(n)
        reserve_change = -company.non_life_value(base) * np.ones(n)
        for line in self.lines:
            factor = {}
            for kind in ("premium", "reserve"):
                s = self.deviations[kind, line.name]
                normal = special.ndtri(u[f"{kind}_{line.name}"].to_numpy())
                factor[kind] = np.exp(s * normal - s**2 / 2)
            losses["premium"] += line.premium * (factor["premium"] - 1)
            losses["reserve"] += line.best_estimate(base) * (factor["reserve"] - 1)
            reserve_change += line.best_estimate(discounts) * factor["reserve"]
        ceded = self._catastrophe(n, rng)
        losses["catastrophe"] = ceded["net"]
        losses["counterparty"] = self._counterparty(u, ceded, rng)

        # Perte totale : réévaluation jointe de tous les postes
        bonds = -self._bonds(ratio, sovereign, corporate)
        cross = -o["equity_usd"] * index * currency
        separate = ("equity", "currency", "property", "premium", "catastrophe", "counterparty")
        total = bonds + cross + life_change + reserve_change + sum(losses[k] for k in separate)
        ten_years = 100 * (ratio[:, 9] ** (-1 / 10) - 1) * (1 + company.market_rates[9])
        shocks = {
            "shock_rate_10y": ten_years,
            "shock_equity": 100 * index,
            "shock_property": 100 * np.expm1(self._quantile(u, "property")),
            "shock_corporate": 100 * corporate,
            "shock_sovereign": 100 * sovereign,
        }
        return pd.DataFrame(losses)[list(RISKS)].assign(total=total, **shocks)

    def simulate(
        self, copula: str = "grouped", n: int | None = None, seed: int | None = None
    ) -> Simulation:
        """Simule les pertes par paquets, pour limiter la mémoire utilisée."""
        n = n or self.options["simulations"]
        seed = self.company.config["seed"] if seed is None else seed
        chunk = self.options["chunk"]
        sizes = [min(chunk, n - done) for done in range(0, n, chunk)]
        streams = np.random.SeedSequence(seed).spawn(len(sizes))
        losses = pd.concat(
            [
                self._losses(size, copula, np.random.default_rng(stream))
                for size, stream in zip(sizes, streams, strict=True)
            ],
            ignore_index=True,
        )
        # Le coût moyen des catastrophes est déjà dans les primes : seul l'écart est une perte.
        mean = losses["catastrophe"].mean()
        losses["catastrophe"] -= mean
        losses["total"] -= mean
        shocks = losses.filter(like="shock_")
        return Simulation(losses["total"].to_numpy(), losses[list(RISKS)], shocks)

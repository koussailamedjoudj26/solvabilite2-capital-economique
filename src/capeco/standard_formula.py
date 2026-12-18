"""Formule standard de Solvabilité II (règlement délégué 2015/35).

Deux jeux de paramètres sont disponibles : `current`, applicable jusqu'au 29 janvier 2027, et
`review`, issu du règlement délégué 2026/269, applicable à partir du 30 janvier 2027. Les numéros
d'articles cités sont ceux du règlement 2015/35.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from capeco import curves
from capeco.life import Assumptions
from capeco.portfolio import Company
from capeco.reinsurance import Programme


@dataclass(frozen=True)
class Regime:
    """Paramètres modifiés par la révision de 2027."""

    name: str
    rates_down_spread_correlation: float
    symmetric_adjustment_bound: float
    cost_of_capital: float
    # Facteur temporel de la marge de risque et plancher (article 37)
    risk_margin_decay: float
    risk_margin_floor: float
    # Facteurs France des périls naturels, et poids des véhicules pour inondation et grêle
    windstorm: float
    earthquake: float
    flood: float
    hail: float
    subsidence: float
    motor_hail: float


REGIMES = {
    "current": Regime(
        "current", 0.5, 0.10, 0.06, 1.0, 1.0, 0.0012, 0.0006, 0.0012, 0.0001, 0.0005, 5
    ),
    "review": Regime(
        "review", 0.25, 0.13, 0.0475, 0.96, 0.5, 0.0012, 0.0006, 0.0012, 0.0002, 0.0006, 10
    ),
}
MOTOR_FLOOD = 1.5

# Annexe II : écarts-types bruts des primes et des provisions, par segment.
PREMIUM_DEVIATION = {1: 0.10, 2: 0.08, 4: 0.08, 5: 0.14}
RESERVE_DEVIATION = {1: 0.09, 2: 0.08, 4: 0.10, 5: 0.11}
# Article 117 : effet forfaitaire de la réassurance non proportionnelle.
NON_PROPORTIONAL = {1: 0.8, 2: 1.0, 4: 0.8, 5: 0.8}
# Annexe IV, restreinte aux segments 1, 2, 4 et 5.
SEGMENTS = [1, 2, 4, 5]
SEGMENT_CORRELATION = np.array(
    [[1, 0.5, 0.25, 0.5], [0.5, 1, 0.25, 0.25], [0.25, 0.25, 1, 0.25], [0.5, 0.25, 0.25, 1]]
)

# Article 176 : (seuil de duration, a, b) par échelon de qualité de crédit.
SPREAD = {
    1: [(0, 0.0, 0.011), (5, 0.055, 0.006), (10, 0.084, 0.005), (15, 0.109, 0.005)],
    2: [(0, 0.0, 0.014), (5, 0.070, 0.007), (10, 0.105, 0.005), (15, 0.130, 0.005)],
    3: [(0, 0.0, 0.025), (5, 0.125, 0.015), (10, 0.200, 0.010), (15, 0.250, 0.010)],
}
# Article 199 : probabilités de défaut par échelon.
DEFAULT_PROBABILITY = {0: 0.00002, 1: 0.0001, 2: 0.0005, 3: 0.0024}

LIFE = ["mortality", "longevity", "expense", "lapse", "catastrophe"]
LIFE_CORRELATION = np.array(
    [
        [1, -0.25, 0.25, 0, 0.25],
        [-0.25, 1, 0.25, 0.25, 0],
        [0.25, 0.25, 1, 0.5, 0.25],
        [0, 0.25, 0.5, 1, 0.25],
        [0.25, 0, 0.25, 0.25, 1],
    ]
)
MARKET = ["interest", "equity", "property", "spread", "currency"]
# Annexe IV de la directive 2009/138/CE.
MODULES = ["market", "counterparty", "life", "non_life"]
MODULE_CORRELATION = np.array(
    [[1, 0.25, 0.25, 0.25], [0.25, 1, 0.25, 0.5], [0.25, 0.25, 1, 0], [0.25, 0.5, 0, 1]]
)


def aggregate(values: list[float], correlation: np.ndarray) -> float:
    """Racine de la forme quadratique des exigences de capital."""
    vector = np.array(values, dtype=float)
    return float(np.sqrt(max(vector @ correlation @ vector, 0)))


def symmetric_adjustment(index: pd.Series, bound: float) -> float:
    """Ajustement symétrique (article 172), avec une moyenne sur les 36 derniers mois."""
    values = index.dropna()
    current, average = values.iloc[-1], values.iloc[-36:].mean()
    return float(np.clip(0.5 * ((current - average) / average - 0.08), -bound, bound))


def spread_stress(quality: int, duration: float) -> float:
    """Baisse relative de valeur d'une obligation (article 176)."""
    duration = max(duration, 1.0)
    start, a, b = [row for row in SPREAD[quality] if duration > row[0]][-1]
    return min(a + b * (duration - start), 1.0)


@dataclass(frozen=True)
class StandardResult:
    """Exigences de capital, du sous-module au SCR."""

    regime: str
    submodules: dict[str, dict[str, float]]
    modules: dict[str, float]
    bscr: float
    operational: float
    tax_adjustment: float
    risk_margin: float
    own_funds: float

    @property
    def scr(self) -> float:
        return self.bscr + self.operational - self.tax_adjustment

    @property
    def ratio(self) -> float:
        return self.own_funds / self.scr


class StandardFormula:
    """Calcul du SCR d'un bilan selon un régime réglementaire."""

    def __init__(self, company: Company, equity_index: pd.Series, regime: str = "current"):
        self.regime = REGIMES[regime]
        self.company = company
        self.options = company.options
        self.programme = Programme.from_options(self.options["reinsurance"])
        self.adjustment = symmetric_adjustment(equity_index, self.regime.symmetric_adjustment_bound)
        ufr = company.config["curve"]["ufr"]
        if regime == "current":
            self.rates = company.rates
            self.shocked = curves.current_shocks(self.rates)
        else:
            self.rates = curves.alternative_rates(company.market_rates, ufr)
            self.shocked = curves.review_shocks(company.market_rates, ufr)
        self.discounts = curves.discount_factors(self.rates)
        self.base_life = company.life_values(Assumptions(), self.discounts)

    # ------------------------------------------------------------------ Marché

    def _interest(self) -> tuple[float, str]:
        """Perte la plus forte entre hausse et baisse des taux (articles 165 à 167)."""
        company, losses = self.company, {}
        for name, shocked in zip(("up", "down"), self.shocked, strict=True):
            discounts = curves.discount_factors(shocked)
            ratio = discounts / self.discounts
            bonds = sum(b.revalue(ratio)[0] - b.value for b in company.bonds.values())
            liabilities = company.life_values(Assumptions(), discounts).sum()
            liabilities += company.non_life_value(discounts)
            base = self.base_life.sum() + company.non_life_value(self.discounts)
            losses[name] = float(liabilities - base - bonds)
        self.interest_losses = losses
        worst = max(losses, key=losses.get)
        return max(losses[worst], 0.0), worst

    def _market(self) -> tuple[dict[str, float], float]:
        options = self.options
        interest, direction = self._interest()
        type1 = options["equity_type1"] * (0.39 + self.adjustment)
        type2 = options["equity_type2"] * (0.49 + self.adjustment)
        values = {
            "interest": interest,
            "equity": aggregate([type1, type2], np.array([[1, 0.75], [0.75, 1]])),
            "property": 0.25 * options["property"],
            # Les obligations des États de l'EEE en monnaie nationale ont un choc nul (art. 180).
            "spread": sum(
                amount * spread_stress(book.quality, duration)
                for book in self.company.bonds.values()
                if book.quality is not None
                for amount, duration in zip(book.amounts, book.durations, strict=True)
            ),
            "currency": 0.25 * options["equity_usd"],
        }
        down = direction == "down"
        a = 0.5 if down else 0.0
        b = self.regime.rates_down_spread_correlation if down else 0.0
        correlation = np.array(
            [
                [1, a, a, b, 0.25],
                [a, 1, 0.75, 0.75, 0.25],
                [a, 0.75, 1, 0.5, 0.25],
                [b, 0.75, 0.5, 1, 0.25],
                [0.25, 0.25, 0.25, 0.25, 1],
            ]
        )
        return values, aggregate([values[name] for name in MARKET], correlation)

    # --------------------------------------------------------------------- Vie

    def _life_loss(self, adverse_only: bool = True, **shock: float) -> float:
        """Hausse des engagements ; seuls les produits pénalisés sont choqués (art. 137 à 143)."""
        change = self.company.life_values(Assumptions(**shock), self.discounts) - self.base_life
        return float(np.maximum(change, 0).sum() if adverse_only else change.sum())

    def _life(self) -> tuple[dict[str, float], float]:
        lapses = {
            "up": self._life_loss(lapse=1.5),
            "down": self._life_loss(lapse=0.5),
            "mass": self._life_loss(mass_lapse=0.4),
        }
        self.lapse_losses = lapses
        values = {
            "mortality": self._life_loss(level=1.15),
            "longevity": self._life_loss(level=0.80),
            "expense": self._life_loss(adverse_only=False, expense=1.10, inflation=0.01),
            "lapse": max(lapses.values()),
            "catastrophe": self._life_loss(excess=0.0015),
        }
        return values, aggregate([values[name] for name in LIFE], LIFE_CORRELATION)

    # ----------------------------------------------------------------- Non-vie

    def _premium_reserve(self) -> float:
        """Risque de primes et de réserve (articles 115 à 117) : trois écarts-types."""
        volumes, deviations = [], []
        for line in self.company.lines.values():
            s, reserve = line.segment, float(line.best_estimate(self.discounts))
            premium = PREMIUM_DEVIATION[s] * NON_PROPORTIONAL[s] * line.premium
            claims = RESERVE_DEVIATION[s] * reserve
            volumes.append(line.premium + reserve)
            deviations.append(math.sqrt(premium**2 + premium * claims + claims**2))
        order = [SEGMENTS.index(line.segment) for line in self.company.lines.values()]
        self.volume = sum(volumes)
        return 3 * aggregate(deviations, SEGMENT_CORRELATION[np.ix_(order, order)])

    def _catastrophe(self) -> tuple[float, float, dict[str, float]]:
        """Catastrophes naturelles et humaines, brutes et nettes (articles 119 à 133).

        Simplification : le portefeuille suit la répartition géographique moyenne du marché, donc
        la perte spécifiée est le facteur France appliqué à la somme assurée totale.
        """
        o, r, p = self.options["non_life"], self.regime, self.programme
        buildings, motor = o["property_sum_insured"], o["motor_sum_insured"]
        storm = r.windstorm * buildings
        hail = r.hail * (buildings + r.motor_hail * motor)
        flood = r.flood * (buildings + MOTOR_FLOOD * motor)
        earthquake = r.earthquake * buildings
        subsidence = r.subsidence * o["residential_sum_insured"]

        def events(loss: float, a: tuple[float, float], b: tuple[float, float]) -> float:
            """Pire des scénarios A et B, chacun composé de deux événements."""
            return max(sum(float(p.storm(share * loss)) for share in pair) for pair in (a, b))

        net = {
            "windstorm": events(storm, (0.8, 0.4), (1.0, 0.2)),
            "hail": events(hail, (0.7, 0.5), (1.0, 0.2)),
            # Couverture annuelle : seul le total des deux événements compte (110 % de la perte).
            "flood": float(p.natcat(1.1 * flood)),
            "earthquake": float(p.natcat(earthquake)),
            "subsidence": float(p.natcat(subsidence)),
        }
        gross = {
            "windstorm": 1.2 * storm,
            "hail": 1.2 * hail,
            "flood": 1.1 * flood,
            "earthquake": earthquake,
            "subsidence": subsidence,
        }
        liability = o["liability_premium"]
        claims = math.floor(liability / (1.15 * o["liability_limit"])) + 1
        vehicles = 0.05 * math.sqrt(o["vehicles"])
        man_made_net = {
            "motor": p.large(1, max(6, vehicles)),
            "fire": p.large(1, o["fire_concentration"]),
            "liability": p.large(claims, liability / claims),
        }
        man_made_gross = [max(6, vehicles), o["fire_concentration"], liability]
        self.catastrophe_detail = net | man_made_net
        self.catastrophe_gross = gross

        def total(natural: dict[str, float], human: list[float]) -> float:
            return math.hypot(*natural.values(), *human)

        natcat = ["flood", "earthquake", "subsidence"]
        ceded = math.hypot(*(gross[k] for k in natcat)) - math.hypot(*(net[k] for k in natcat))
        other_gross = math.hypot(gross["windstorm"], gross["hail"], *man_made_gross)
        other_net = math.hypot(net["windstorm"], net["hail"], *man_made_net.values())
        mitigation = {"natcat": ceded, "other": other_gross - other_net}
        return total(gross, man_made_gross), total(net, list(man_made_net.values())), mitigation

    def _non_life(self) -> tuple[dict[str, float], float, dict[str, float]]:
        gross, net, mitigation = self._catastrophe()
        values = {"premium_reserve": self._premium_reserve(), "catastrophe": net}
        self.gross_catastrophe = gross
        module = aggregate(list(values.values()), np.array([[1, 0.25], [0.25, 1]]))
        return values, module, mitigation

    # ------------------------------------------------------------- Contrepartie

    def _counterparty(self, mitigation: dict[str, float]) -> tuple[dict[str, float], float]:
        """Risque de défaut (articles 189 à 202)."""
        exposures = [(b["quality"], b["amount"]) for b in self.options["cash"]]
        for item in self.options["reinsurance"]["recoverables"]:
            covered = sum(item[name] * mitigation[name] for name in mitigation)
            exposures.append((item["quality"], 0.5 * (item["amount"] + 0.5 * covered)))
        type1 = type1_capital(exposures)
        late = self.options["receivables_late"]
        type2 = 0.15 * (self.options["receivables"] - late) + 0.90 * late
        values = {"type1": type1, "type2": type2}
        return values, aggregate([type1, type2], np.array([[1, 0.75], [0.75, 1]]))

    # -------------------------------------------------------------- Agrégation

    def _operational(self, bscr: float) -> float:
        """Article 204, avec des primes stables d'une année sur l'autre."""
        life_premium = sum(product.premium for product in self.company.products)
        premiums = 0.04 * life_premium + 0.03 * self.options["non_life"]["gross_premium"]
        non_life = float(self.company.non_life_value(self.discounts)) + self.company.recoverables
        provisions = 0.0045 * max(self.base_life.sum(), 0) + 0.03 * max(non_life, 0)
        return min(0.3 * bscr, max(premiums, provisions))

    def _tax(self, loss: float) -> float:
        """Article 207 : absorption limitée aux impôts différés passifs du bilan."""
        return min(self.options["tax_rate"] * loss, self.options["deferred_tax_liability"])

    def _risk_margin(self, life: float, non_life: dict[str, float], other: float) -> float:
        """Article 37, avec des SCR futurs proportionnels aux meilleures estimations restantes."""
        life_run_off = sum(abs(p.run_off(self.discounts)) for p in self.company.products)
        reserves = sum(line.run_off(self.discounts) for line in self.company.lines.values())
        life_path = life * life_run_off / life_run_off[0]
        reserve_path = reserves / reserves[0]
        # Les primes et les catastrophes futures sortent du périmètre après la première année.
        reserve_only = self._reserve_capital()
        non_life_path = reserve_only * reserve_path
        non_life_path[0] = non_life["module"]
        capital = np.sqrt(life_path**2 + non_life_path**2)
        capital += other * (life_run_off / life_run_off[0] + reserve_path) / 2
        years = np.arange(len(self.discounts))
        decay = np.maximum(self.regime.risk_margin_decay**years, self.regime.risk_margin_floor)
        return float(self.regime.cost_of_capital * (decay * capital[:-1] * self.discounts).sum())

    def _reserve_capital(self) -> float:
        lines = list(self.company.lines.values())
        order = [SEGMENTS.index(line.segment) for line in lines]
        deviations = [
            RESERVE_DEVIATION[line.segment] * float(line.best_estimate(self.discounts))
            for line in lines
        ]
        return 3 * aggregate(deviations, SEGMENT_CORRELATION[np.ix_(order, order)])

    def compute(self) -> StandardResult:
        market, market_total = self._market()
        life, life_total = self._life()
        non_life, non_life_total, mitigation = self._non_life()
        counterparty, counterparty_total = self._counterparty(mitigation)
        submodules = {
            "market": market,
            "counterparty": counterparty,
            "life": life,
            "non_life": non_life,
        }
        totals = [market_total, counterparty_total, life_total, non_life_total]
        bscr = aggregate(totals, MODULE_CORRELATION)
        operational = self._operational(bscr)
        margin = self._risk_margin(
            life_total, non_life | {"module": non_life_total}, operational + counterparty["type1"]
        )
        base = self.company.life_values(Assumptions(), self.company.discounts).sum()
        base += self.company.non_life_value(self.company.discounts)
        current = self.base_life.sum() + self.company.non_life_value(self.discounts)
        own_funds = self.company.net_assets - float(current - base) - margin
        return StandardResult(
            self.regime.name,
            submodules,
            dict(zip(MODULES, totals, strict=True)),
            bscr,
            operational,
            self._tax(bscr + operational),
            margin,
            own_funds,
        )


def type1_capital(exposures: list[tuple[int, float]]) -> float:
    """Articles 200 et 201 : variance des pertes de défaut, puis multiple de l'écart-type."""
    qualities = sorted({quality for quality, _ in exposures})
    probability = np.array([DEFAULT_PROBABILITY[q] for q in qualities])
    totals = np.array([sum(x for q, x in exposures if q == quality) for quality in qualities])
    squares = np.array([sum(x**2 for q, x in exposures if q == quality) for quality in qualities])
    spread = probability * (1 - probability)
    denominator = 1.25 * np.add.outer(probability, probability)
    denominator -= np.outer(probability, probability)
    between = totals @ (np.outer(spread, spread) / denominator) @ totals
    within = (1.5 * spread / (2.5 - probability)) @ squares
    deviation, total = math.sqrt(between + within), totals.sum()
    if deviation <= 0.07 * total:
        return 3 * deviation
    if deviation <= 0.20 * total:
        return min(5 * deviation, total)
    return float(total)


def decompose_review(company: Company, equity_index: pd.Series) -> pd.DataFrame:
    """Effet de la révision de 2027 sur le SCR, mesure par mesure, à partir des règles de 2026."""
    current, review = REGIMES["current"], REGIMES["review"]
    perils = {k: getattr(review, k) for k in ("hail", "subsidence", "motor_hail")}
    steps = {
        "Règles actuelles": {},
        "Corrélation taux-spread": {
            "rates_down_spread_correlation": review.rates_down_spread_correlation
        },
        "Ajustement symétrique": {"symmetric_adjustment_bound": review.symmetric_adjustment_bound},
        "Périls naturels": perils,
        "Marge de risque": {
            "cost_of_capital": review.cost_of_capital,
            "risk_margin_decay": review.risk_margin_decay,
            "risk_margin_floor": review.risk_margin_floor,
        },
    }
    rows, changes = [], {}
    for name, change in steps.items():
        changes |= change
        formula = StandardFormula(company, equity_index, "current")
        formula.regime = replace(current, **changes)
        formula.adjustment = symmetric_adjustment(
            equity_index, formula.regime.symmetric_adjustment_bound
        )
        rows.append((name, formula.compute()))
    rows.append(
        (
            "Chocs de taux et extrapolation",
            StandardFormula(company, equity_index, "review").compute(),
        )
    )
    return pd.DataFrame(
        [
            {
                "step": name,
                "bscr": result.bscr,
                "scr": result.scr,
                "risk_margin": result.risk_margin,
                "own_funds": result.own_funds,
                "ratio": result.ratio,
            }
            for name, result in rows
        ]
    )

"""Étude complète : tableaux, indicateurs et figures de reports/."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from capeco import plots
from capeco.calibration import Calibration, Marginal, calibrate
from capeco.capital import (
    module_capital,
    quantile_interval,
    summary,
    tail_value_at_risk,
    typical_scenario,
    value_at_risk,
)
from capeco.config import resolve_path
from capeco.data import load
from capeco.internal_model import InternalModel, Simulation
from capeco.portfolio import Company
from capeco.standard_formula import (
    LIFE,
    LIFE_CORRELATION,
    MODULE_CORRELATION,
    StandardFormula,
    StandardResult,
    aggregate,
    decompose_review,
)

logger = logging.getLogger(__name__)

COPULA_LABELS = {
    "independent": "Indépendance",
    "gaussian": "Gaussienne",
    "grouped": "Student sur les marchés (retenue)",
    "student": "Student sur tous les risques",
    "comonotonic": "Comonotonie",
}


@dataclass(frozen=True)
class Study:
    """Objets communs à l'étude et à l'application."""

    config: dict[str, Any]
    curve: pd.DataFrame
    market: pd.DataFrame
    company: Company
    calibration: Calibration

    @classmethod
    def load(cls, config: dict[str, Any]) -> Study:
        curve, market = load(config, "curve"), load(config, "market")
        calibration = calibrate(config, curve, market, load(config, "triangles"))
        return cls(config, curve, market, Company.from_market(config, curve, market), calibration)

    def standard(self, regime: str = "current") -> StandardResult:
        return StandardFormula(self.company, self.market["equity"], regime).compute()


def balance_sheet(study: Study, standard: StandardResult) -> pd.DataFrame:
    """Bilan prudentiel selon les règles actuelles."""
    company = study.company
    rows = [("actif", name, value) for name, value in company.assets.items()]
    rows += [("passif", name, value) for name, value in company.liabilities.items()]
    rows.append(("passif", "risk_margin", standard.risk_margin))
    rows.append(("fonds propres", "own_funds", standard.own_funds))
    return pd.DataFrame(rows, columns=["side", "item", "amount"])


def standard_table(results: list[StandardResult]) -> pd.DataFrame:
    """Exigences de capital des deux régimes, du sous-module au SCR."""
    columns = {}
    for result in results:
        values = {}
        for module, items in result.submodules.items():
            values |= {(module, name): value for name, value in items.items()}
            values[module, "total"] = result.modules[module]
        values |= {
            ("scr", "bscr"): result.bscr,
            ("scr", "operational"): result.operational,
            ("scr", "tax_adjustment"): -result.tax_adjustment,
            ("scr", "total"): result.scr,
            ("balance", "risk_margin"): result.risk_margin,
            ("balance", "own_funds"): result.own_funds,
            ("balance", "ratio"): result.ratio,
        }
        columns[result.regime] = pd.Series(values)
    return pd.DataFrame(columns).rename_axis(["module", "item"]).reset_index()


def comparison_table(standard: StandardResult, simulation: Simulation) -> pd.DataFrame:
    """Capital isolé de chaque risque dans les deux approches."""
    s, losses = standard.submodules, simulation.standalone
    internal = losses.apply(value_at_risk)
    both = value_at_risk((losses["premium"] + losses["reserve"]).to_numpy())
    longevity = aggregate(
        [s["life"]["mortality"], s["life"]["longevity"]], np.array([[1, -0.25], [-0.25, 1]])
    )
    rows = [
        ("market", "Taux d'intérêt", s["market"]["interest"], internal["interest"]),
        ("market", "Actions", s["market"]["equity"], internal["equity"]),
        ("market", "Immobilier", s["market"]["property"], internal["property"]),
        ("market", "Marges des entreprises", s["market"]["spread"], internal["corporate_spread"]),
        ("market", "Marges souveraines", 0.0, internal["sovereign_spread"]),
        ("market", "Change", s["market"]["currency"], internal["currency"]),
        ("life", "Mortalité et longévité", longevity, internal["mortality"]),
        ("life", "Rachats", s["life"]["lapse"], internal["lapse"]),
        ("life", "Frais", s["life"]["expense"], internal["expense"]),
        ("life", "Pandémie", s["life"]["catastrophe"], internal["pandemic"]),
        ("non_life", "Primes et réserves", s["non_life"]["premium_reserve"], both),
        ("non_life", "Catastrophes", s["non_life"]["catastrophe"], internal["catastrophe"]),
        (
            "counterparty",
            "Contrepartie",
            standard.modules["counterparty"],
            internal["counterparty"],
        ),
    ]
    return pd.DataFrame(rows, columns=["module", "risk", "standard", "internal"])


def bridge(standard: StandardResult, simulation: Simulation) -> pd.DataFrame:
    """Passage de la formule standard au modèle interne.

    Les capitaux isolés du modèle interne sont d'abord agrégés avec les matrices réglementaires.
    On sépare ainsi l'effet des lois marginales de celui des dépendances.
    """
    losses = simulation.standalone
    internal = losses.apply(value_at_risk)
    # Le risque de taux du modèle porte sur la hausse : le paramètre A des corrélations est nul.
    market = np.array(
        [
            [1, 0, 0, 0, 0.25],
            [0, 1, 0.75, 0.75, 0.25],
            [0, 0.75, 1, 0.5, 0.25],
            [0, 0.75, 0.5, 1, 0.25],
            [0.25, 0.25, 0.25, 0.25, 1],
        ]
    )
    names = ["interest", "equity", "property", "corporate_spread", "currency"]
    life = {
        "mortality": 0.0,
        "longevity": internal["mortality"],
        "expense": internal["expense"],
        "lapse": internal["lapse"],
        "catastrophe": internal["pandemic"],
    }
    premium_reserve = value_at_risk((losses["premium"] + losses["reserve"]).to_numpy())
    non_life = aggregate(
        [premium_reserve, internal["catastrophe"]], np.array([[1, 0.25], [0.25, 1]])
    )

    def total(spread: float) -> float:
        values = [internal[name] for name in names]
        values[3] = spread
        modules = [
            aggregate(values, market),
            internal["counterparty"],
            aggregate([life[name] for name in LIFE], LIFE_CORRELATION),
            non_life,
        ]
        return aggregate(modules, MODULE_CORRELATION)

    without = total(internal["corporate_spread"])
    spreads = value_at_risk((losses["corporate_spread"] + losses["sovereign_spread"]).to_numpy())
    with_sovereign = total(spreads)
    final = value_at_risk(simulation.total)
    rows = [
        ("Formule standard", standard.bscr),
        ("Lois marginales propres", without - standard.bscr),
        ("Ajout du risque souverain", with_sovereign - without),
        ("Dépendances simulées", final - with_sovereign),
        ("Modèle interne", final),
    ]
    return pd.DataFrame(rows, columns=["step", "amount"])


def internal_scr(study: Study, standard: StandardResult, capital: float) -> dict[str, float]:
    """SCR du modèle interne, avec le risque opérationnel et l'impôt de la formule standard."""
    options = study.company.options
    before_tax = capital + standard.operational
    tax = min(options["tax_rate"] * before_tax, options["deferred_tax_liability"])
    scr = before_tax - tax
    return {"capital": capital, "scr": scr, "ratio": standard.own_funds / scr}


def copula_table(model: InternalModel, central: Simulation) -> pd.DataFrame:
    """Effet de la structure de dépendance sur le capital."""
    rows = []
    for copula, label in COPULA_LABELS.items():
        run = central if copula == "grouped" else model.simulate(copula)
        isolated = run.standalone.apply(value_at_risk).sum()
        capital = value_at_risk(run.total)
        rows.append(
            {
                "copula": label,
                "var_995": capital,
                "tvar_99": tail_value_at_risk(run.total),
                "diversification": 1 - capital / isolated,
            }
        )
        logger.info("%s : %.0f", label, capital)
    return pd.DataFrame(rows)


def sensitivity_table(study: Study, central: float) -> pd.DataFrame:
    """Effet sur le capital des hypothèses les moins bien connues, à aléas identiques."""
    options, calibration = study.config["internal"], study.calibration
    life, cat = options["life"], options["catastrophe"]
    links = options["correlations"]

    def marginal(name: str, value: Marginal) -> Calibration:
        return replace(calibration, marginals=calibration.marginals | {name: value})

    sovereign = calibration.marginals["sovereign"]
    doubled = Marginal(2 * sovereign.scale, sovereign.degrees)
    cases = {
        "Copule de marché à 5 degrés de liberté": (calibration, {"copula_degrees": 5}),
        "Immobilier : volatilité estimée sur l'indice": (
            marginal("property", Marginal(calibration.property_estimate, np.inf)),
            {},
        ),
        "Immobilier : volatilité de 12 %": (marginal("property", Marginal(0.12, np.inf)), {}),
        "Marges souveraines : volatilité doublée": (marginal("sovereign", doubled), {}),
        "Primes et réserves : écarts-types réglementaires": (
            calibration,
            {"deviations": "standard"},
        ),
        "Corrélation taux-réserves : 0": (
            calibration,
            {"correlations": links | {"rates_reserve": 0.0}},
        ),
        "Corrélation taux-réserves : 0,5": (
            calibration,
            {"correlations": links | {"rates_reserve": 0.5}},
        ),
        "Mortalité : incertitude de niveau doublée": (
            calibration,
            {"life": life | {"mortality_level": 2 * life["mortality_level"]}},
        ),
        "Rachats massifs : probabilité de 5 %": (
            calibration,
            {"life": life | {"mass_lapse": life["mass_lapse"] | {"probability": 0.05}}},
        ),
        "Tempête : perte bicentennale doublée": (
            calibration,
            {
                "catastrophe": cat
                | {"storm": cat["storm"] | {"return_200": 2 * cat["storm"]["return_200"]}}
            },
        ),
    }
    rows = []
    for name, (parameters, changes) in cases.items():
        run = InternalModel(study.company, parameters, **changes).simulate()
        capital = value_at_risk(run.total)
        rows.append({"case": name, "var_995": capital, "change": capital / central - 1})
        logger.info("%s : %.0f", name, capital)
    return pd.DataFrame(rows)


def measures_table(simulation: Simulation) -> pd.DataFrame:
    """Capital économique selon la mesure de risque, avec l'erreur de simulation."""
    rows = []
    for level, label in (
        (0.99, "VaR 99 %"),
        (0.995, "VaR 99,5 % (Solvabilité II)"),
        (0.9995, "VaR 99,95 %"),
    ):
        low, high = quantile_interval(simulation.total, level)
        rows.append((label, value_at_risk(simulation.total, level), low, high))
    tail = tail_value_at_risk(simulation.total, 0.99)
    worst = np.sort(simulation.total)[int(0.99 * len(simulation.total)) :]
    error = 1.96 * worst.std() / np.sqrt(len(worst))
    rows.append(("TVaR 99 %", tail, tail - error, tail + error))
    return pd.DataFrame(rows, columns=["measure", "capital", "low", "high"])


def marginal_table(calibration: Calibration) -> pd.DataFrame:
    """Lois marginales de marché et quantiles à 99,5 %."""
    rows = []
    for name, law in calibration.marginals.items():
        low, high = law.quantile(np.array([0.005, 0.995]))
        rows.append((name, law.scale, law.degrees, low, high))
    return pd.DataFrame(rows, columns=["factor", "scale", "degrees", "q005", "q995"])


def replay_summary(history: pd.Series, simulation: Simulation) -> dict[str, float]:
    """Pertes de marché rejouées sur le passé, face aux quantiles du modèle."""
    market = simulation.modules()["market"] - simulation.standalone["property"]
    capital = value_at_risk(market)
    worst = history.groupby(history.index.year).max().nlargest(4)
    return {
        "market_capital": capital,
        "windows": len(history),
        "above_capital": int((history > capital).sum()),
        "share_above_var_95": float((history > value_at_risk(market, 0.95)).mean()),
        "worst_years": {str(year): float(loss) for year, loss in worst.items()},
    }


def evaluate(config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Lance l'étude et écrit reports/."""
    study = Study.load(config)
    current, review = study.standard("current"), study.standard("review")
    model = InternalModel(study.company, study.calibration)
    simulation = model.simulate()
    capital = value_at_risk(simulation.total)
    logger.info("Formule standard : %.0f, modèle interne : %.0f", current.bscr, capital)

    history = model.replay(study.curve, study.market)
    replay = replay_summary(history, simulation)

    factors = study.calibration.market_factors
    tables = {
        "balance_sheet": balance_sheet(study, current),
        "standard_formula": standard_table([current, review]),
        "review_2027": decompose_review(study.company, study.market["equity"]),
        "marginals": marginal_table(study.calibration),
        "market_correlation": pd.DataFrame(
            study.calibration.market_correlation, factors, factors
        ).reset_index(names="factor"),
        "underwriting_deviations": study.calibration.deviations,
        "internal_risks": summary(simulation),
        "measures": measures_table(simulation),
        "comparison": comparison_table(current, simulation),
        "bridge": bridge(current, simulation),
        "replay": history.rename_axis("month").reset_index(),
        "copulas": copula_table(model, simulation),
        "sensitivity": sensitivity_table(study, capital),
    }
    reports = resolve_path(config, "reports")
    for folder in ("tables", "figures"):
        (reports / folder).mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(reports / "tables" / f"{name}.csv", index=False, float_format="%.5g")

    low, high = quantile_interval(simulation.total)
    metrics = {
        "valuation_date": str(config["valuation_date"]),
        "simulations": len(simulation.total),
        "standard": {"bscr": current.bscr, "scr": current.scr, "ratio": current.ratio},
        "review": {"bscr": review.bscr, "scr": review.scr, "ratio": review.ratio},
        "internal": internal_scr(study, current, capital) | {"low": low, "high": high},
        "modules": module_capital(simulation).to_dict(),
        "replay": replay,
        "copula_degrees": study.calibration.degrees,
        "typical_scenario": typical_scenario(simulation).to_dict(),
    }
    (reports / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    plots.render(study, current, simulation, tables, reports / "figures")
    plots.replay(history, replay["market_capital"], reports / "figures" / "replay.png")
    return tables

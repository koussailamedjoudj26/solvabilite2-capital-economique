"""Calibration du modèle interne : lois marginales, dépendances et risques non-vie."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from capeco.reserving import company_risks
from capeco.standard_formula import NON_PROPORTIONAL, PREMIUM_DEVIATION, RESERVE_DEVIATION

MONTHS = 12
# Annexe XVII : crédibilité des paramètres propres pour dix années de données, branches longues.
CREDIBILITY = 0.74
GRID = [3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100, np.inf]


@dataclass(frozen=True)
class Marginal:
    """Loi de Student centrée ; loi normale si `degrees` est infini."""

    scale: float
    degrees: float

    @classmethod
    def fit(cls, changes: np.ndarray, minimum: float) -> Marginal:
        """Degrés de liberté par maximum de vraisemblance, au moins égaux à `minimum`.

        L'échelle est ensuite fixée pour retrouver l'écart-type historique. La vraisemblance
        seule privilégie le centre de la loi et sous-estime les crises observées.
        """
        x = np.asarray(changes, dtype=float)
        x = x - x.mean()

        def loss(parameters: np.ndarray) -> float:
            degrees = minimum + np.exp(parameters[1])
            return -stats.t.logpdf(x, degrees, scale=np.exp(parameters[0])).sum()

        start = [np.log(x.std()), np.log(5.0)]
        found = optimize.minimize(loss, start, method="Nelder-Mead")
        degrees = minimum + np.exp(found.x[1])
        if degrees > 100:
            return cls(float(x.std()), np.inf)
        return cls(float(x.std() * np.sqrt((degrees - 2) / degrees)), float(degrees))

    def quantile(self, u: np.ndarray) -> np.ndarray:
        if np.isinf(self.degrees):
            return self.scale * special.ndtri(u)
        return self.scale * special.stdtrit(self.degrees, u)


@dataclass(frozen=True)
class RateComponents:
    """Composantes principales des variations annuelles de la courbe."""

    loadings: np.ndarray
    explained: np.ndarray
    scores: pd.DataFrame

    @classmethod
    def fit(cls, curve: pd.DataFrame, number: int) -> RateComponents:
        changes = curve.diff(MONTHS).dropna()
        centered = changes - changes.mean()
        _, singular, vectors = np.linalg.svd(centered.to_numpy(), full_matrices=False)
        loadings = vectors[:number]
        # Convention : un score positif fait monter les taux longs.
        loadings = loadings * np.sign(loadings[:, -1])[:, None]
        loadings[0] *= np.sign(loadings[0].sum())
        names = [f"rates_{i + 1}" for i in range(number)]
        scores = pd.DataFrame(centered.to_numpy() @ loadings.T, centered.index, names)
        return cls(loadings, (singular**2 / (singular**2).sum())[:number], scores)


def annual_changes(market: pd.DataFrame, starts: dict[str, str]) -> dict[str, pd.Series]:
    """Variations annuelles glissantes, observées chaque mois."""
    result = {}
    for name, start in starts.items():
        series = market[name].dropna().loc[str(start) :]
        series = np.log(series) if name in ("equity", "currency") else series
        result[name] = series.diff(MONTHS).dropna()
    return result


def property_volatility(prices: pd.Series) -> tuple[float, float]:
    """Volatilité annuelle des prix immobiliers après correction du lissage (Geltner, 1993).

    Les indices publiés réagissent avec retard : la croissance trimestrielle est autocorrélée.
    Renvoie la volatilité corrigée et le coefficient de lissage.
    """
    growth = np.log(prices.dropna()).diff().dropna().to_numpy()
    centered = growth - growth.mean()
    smoothing = float((centered[:-1] @ centered[1:]) / (centered[:-1] @ centered[:-1]))
    smoothing = min(max(smoothing, 0.0), 0.95)
    underlying = (growth[1:] - smoothing * growth[:-1]) / (1 - smoothing)
    return 2 * float(underlying.std(ddof=1)), smoothing


def rank_correlation(changes: pd.DataFrame) -> pd.DataFrame:
    """Corrélations linéaires d'une copule elliptique, déduites du tau de Kendall."""
    tau = changes.corr(method="kendall")
    return np.sin(np.pi / 2 * tau)


def nearest_correlation(matrix: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    """Matrice de corrélation définie positive proche, par troncature des valeurs propres."""
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    if values.min() >= floor:
        return matrix
    fixed = vectors @ np.diag(np.maximum(values, floor)) @ vectors.T
    scale = 1 / np.sqrt(np.diag(fixed))
    return fixed * np.outer(scale, scale)


def student_degrees(changes: pd.DataFrame, correlation: np.ndarray) -> tuple[float, pd.Series]:
    """Degrés de liberté de la copule de Student, par vraisemblance des rangs normalisés."""
    ranks = changes.rank() / (len(changes) + 1)
    size = changes.shape[1]
    values = {}
    for degrees in GRID:
        if np.isinf(degrees):
            x = special.ndtri(ranks.to_numpy())
            joint = stats.multivariate_normal.logpdf(x, np.zeros(size), correlation)
            single = stats.norm.logpdf(x).sum(axis=1)
        else:
            x = special.stdtrit(degrees, ranks.to_numpy())
            joint = stats.multivariate_t.logpdf(x, np.zeros(size), correlation, degrees)
            single = stats.t.logpdf(x, degrees).sum(axis=1)
        # Les fenêtres annuelles se recouvrent : environ une observation utile par an.
        values[degrees] = (joint - single).sum() / MONTHS
    profile = pd.Series(values)
    return float(profile.idxmax()), profile


def size_curve(risks: pd.DataFrame, line: str, volume: str, deviation: str) -> tuple[float, float]:
    """Droite log(volatilité) = a + b log(volume) entre assureurs d'une branche."""
    rows = risks[(risks["line"] == line) & (risks[deviation] > 0)]
    slope, intercept = np.polyfit(np.log(rows[volume]), np.log(rows[deviation]), 1)
    return float(intercept), float(slope)


def underwriting_deviations(config: dict[str, Any], risks: pd.DataFrame) -> pd.DataFrame:
    """Volatilités des primes et des provisions de chaque branche.

    Pour les branches présentes dans les données de la CAS, l'estimation tient compte de la
    taille de l'assureur, puis elle est combinée au paramètre réglementaire avec la crédibilité
    de l'annexe XVII. Les autres branches gardent le paramètre réglementaire.
    """
    available = set(risks["line"])
    rows = []
    for name, options in config["company"]["non_life"]["lines"].items():
        s = options["segment"]
        standard = {
            "premium": PREMIUM_DEVIATION[s] * NON_PROPORTIONAL[s],
            "reserve": RESERVE_DEVIATION[s],
        }
        for kind, reference in standard.items():
            own, retained = np.nan, reference
            if name in available:
                a, b = size_curve(risks, name, kind, f"{kind}_cv")
                own = float(np.exp(a + b * np.log(options[kind])))
                retained = CREDIBILITY * own + (1 - CREDIBILITY) * reference
            rows.append((name, kind, options[kind], reference, own, retained))
    columns = ["line", "kind", "volume", "standard", "own", "retained"]
    return pd.DataFrame(rows, columns=columns)


@dataclass(frozen=True)
class Calibration:
    """Paramètres estimés du modèle interne."""

    components: RateComponents
    marginals: dict[str, Marginal]
    market_factors: list[str]
    market_correlation: np.ndarray
    degrees: float
    degrees_profile: pd.Series
    corporate_beta: float
    property_estimate: float
    property_smoothing: float
    changes: pd.DataFrame
    deviations: pd.DataFrame
    company_risks: pd.DataFrame


def calibrate(
    config: dict[str, Any], curve: pd.DataFrame, market: pd.DataFrame, triangles: pd.DataFrame
) -> Calibration:
    options = config["internal"]
    minimum = options["min_degrees"]
    components = RateComponents.fit(curve, options["rate_components"])
    history = annual_changes(market, options["history_start"])
    marginals = {
        name: Marginal.fit(values.to_numpy(), minimum)
        for name, values in {**dict(components.scores.items()), **history}.items()
    }
    estimated, smoothing = property_volatility(market["property"])
    marginals["property"] = Marginal(options["property_volatility"], np.inf)

    changes = components.scores.join(pd.DataFrame(history)).dropna()
    estimated_part = rank_correlation(changes)
    degrees, profile = student_degrees(changes, nearest_correlation(estimated_part.to_numpy()))
    factors = [*changes.columns, "property"]
    matrix = estimated_part.reindex(index=factors, columns=factors, fill_value=0.0)
    matrix.loc["property", "property"] = 1.0
    for name, value in options["property_correlations"].items():
        matrix.loc["property", name] = matrix.loc[name, "property"] = value
    correlation = nearest_correlation(matrix.to_numpy())

    start = str(options["history_start"]["corporate"])
    pair = market.loc[start:, ["corporate", "corporate_aaa"]].diff(MONTHS).dropna()
    beta = float(pair["corporate"].cov(pair["corporate_aaa"]) / pair["corporate"].var())
    risks = company_risks(triangles)
    return Calibration(
        components,
        marginals,
        factors,
        correlation,
        degrees,
        profile,
        beta,
        estimated,
        smoothing,
        changes,
        underwriting_deviations(config, risks),
        risks,
    )

"""Figures du rapport."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from capeco.capital import value_at_risk
from capeco.curves import alternative_rates, current_shocks, review_shocks
from capeco.internal_model import Simulation
from capeco.standard_formula import StandardResult

if TYPE_CHECKING:
    from capeco.evaluation import Study

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": 160,
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.linewidth": 2,
        "legend.frameon": False,
    }
)

RISK_LABELS = {
    "interest": "Taux d'intérêt",
    "equity": "Actions",
    "property": "Immobilier",
    "corporate_spread": "Marges des entreprises",
    "sovereign_spread": "Marges souveraines",
    "currency": "Change",
    "mortality": "Mortalité et longévité",
    "lapse": "Rachats",
    "expense": "Frais",
    "pandemic": "Pandémie",
    "premium": "Primes",
    "reserve": "Réserves",
    "catastrophe": "Catastrophes",
    "counterparty": "Contrepartie",
    "interaction": "Interactions",
}


def _save(figure: plt.Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def comparison(table: pd.DataFrame, path: Path) -> None:
    """Capital isolé de chaque risque dans les deux approches."""
    table = table.iloc[::-1]
    positions = np.arange(len(table))
    figure, axis = plt.subplots(figsize=(8, 6))
    for column, color, label, shift in (
        ("standard", BLUE, "Formule standard", 0.2),
        ("internal", ORANGE, "Modèle interne", -0.2),
    ):
        bars = axis.barh(positions + shift, table[column], 0.38, color=color, label=label)
        labels = [f"{value:.0f}" for value in table[column]]
        axis.bar_label(bars, labels=labels, padding=4, color=MUTED, fontsize=9)
    axis.set_yticks(positions, table["risk"])
    axis.grid(axis="y", visible=False)
    axis.set(title="Capital de chaque risque pris isolément", xlabel="Millions d'euros")
    axis.legend(loc="lower right")
    _save(figure, path)


def bridge(table: pd.DataFrame, path: Path) -> None:
    """Passage de la formule standard au modèle interne."""
    amounts = table["amount"].to_numpy()
    tops = np.cumsum(amounts[:-1])
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for i, amount in enumerate(amounts):
        total = i in (0, len(amounts) - 1)
        low = 0 if total else min(tops[i], tops[i] - amount)
        color = BLUE if total else (ORANGE if amount > 0 else GREEN)
        axis.bar(i, abs(amount), 0.6, bottom=low, color=color)
        text = f"{amount:.0f}" if total else f"{amount:+.0f}"
        axis.text(i, low + abs(amount) + 8, text, ha="center", color=INK)
        if i < len(amounts) - 1:
            axis.plot([i + 0.3, i + 0.7], [tops[i]] * 2, color=MUTED, linewidth=1)
    labels = [
        "Formule\nstandard",
        "Lois marginales\npropres",
        "Ajout du risque\nsouverain",
        "Dépendances\nsimulées",
        "Modèle\ninterne",
    ]
    axis.set_xticks(range(len(amounts)), labels)
    axis.grid(axis="x", visible=False)
    axis.set(
        title="De la formule standard au modèle interne",
        ylabel="Capital avant risque opérationnel et impôt, M€",
    )
    _save(figure, path)


def distribution(simulation: Simulation, bscr: float, path: Path) -> None:
    """Distribution de la perte à un an, et niveaux de capital."""
    losses = simulation.total
    capital = value_at_risk(losses)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(np.quantile(losses, 0.0005), np.quantile(losses, 0.9998), 90)
    weights = np.full(len(losses), 1 / len(losses))
    _, _, patches = axis.hist(losses, bins, weights=weights, color=BLUE, alpha=0.6)
    for patch in patches:
        if patch.get_x() >= capital:
            patch.set(facecolor=ORANGE, alpha=1)
    for value, color, label in (
        (capital, ORANGE, f"Modèle interne : {capital:.0f} M€"),
        (bscr, INK, f"Formule standard : {bscr:.0f} M€"),
    ):
        axis.axvline(value, color=color, linestyle="--", linewidth=1.5, label=label)
    axis.legend(loc="upper left")
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.set(
        title="Perte de fonds propres à un an",
        xlabel="Perte, en millions d'euros (négative : gain)",
        ylabel="Part des simulations",
    )
    _save(figure, path)


def allocation(table: pd.DataFrame, path: Path) -> None:
    """Capital isolé et contribution au capital diversifié."""
    table = table.dropna(subset="standalone").sort_values("contribution")
    positions = np.arange(len(table))
    figure, axis = plt.subplots(figsize=(8, 5.5))
    axis.hlines(
        positions, table["contribution"], table["standalone"], color=GRID, linewidth=3, zorder=1
    )
    axis.plot(table["standalone"], positions, "o", color=BLUE, markersize=8, label="Isolé")
    axis.plot(
        table["contribution"],
        positions,
        "o",
        color=ORANGE,
        markersize=8,
        label="Contribution (Euler)",
    )
    axis.set_yticks(positions, [RISK_LABELS[name] for name in table["risk"]])
    axis.grid(axis="y", visible=False)
    axis.axvline(0, color=MUTED, linewidth=1)
    axis.set(
        title="Le capital isolé surestime le poids réel d'un risque", xlabel="Millions d'euros"
    )
    axis.legend(loc="lower right")
    _save(figure, path)


def copulas(table: pd.DataFrame, path: Path) -> None:
    """Capital selon la structure de dépendance."""
    table = table.iloc[::-1]
    figure, axis = plt.subplots(figsize=(8, 3.6))
    colors = [ORANGE if "retenue" in name else BLUE for name in table["copula"]]
    bars = axis.barh(table["copula"], table["var_995"], 0.6, color=colors)
    labels = [f"{value:.0f}" for value in table["var_995"]]
    axis.bar_label(bars, labels=labels, padding=4, color=MUTED)
    axis.grid(axis="y", visible=False)
    axis.set(title="Capital selon la dépendance entre risques", xlabel="VaR 99,5 %, M€")
    _save(figure, path)


def rate_shocks(study: Study, path: Path) -> None:
    """Chocs de taux avant et après la révision de 2027."""
    company, ufr = study.company, study.config["curve"]["ufr"]
    terms = np.arange(1, 61)
    cases = [
        ("Règles actuelles", company.rates, current_shocks(company.rates)),
        (
            "Règles applicables au 30 janvier 2027",
            alternative_rates(company.market_rates, ufr),
            review_shocks(company.market_rates, ufr),
        ),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for axis, (title, base, (up, down)) in zip(axes, cases, strict=True):
        axis.plot(terms, base[:60], color=INK, label="Courbe centrale")
        axis.plot(terms, up[:60], color=ORANGE, label="Hausse")
        axis.plot(terms, down[:60], color=BLUE, label="Baisse")
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.set(title=title, xlabel="Échéance, en années")
    axes[0].set_ylabel("Taux sans risque")
    axes[0].legend(loc="upper right")
    _save(figure, path)


def sovereign(study: Study, path: Path) -> None:
    """Écart de taux entre la France et l'Allemagne."""
    series = 100 * study.market["sovereign"].dropna().loc["1999-01":]
    figure, axis = plt.subplots(figsize=(8, 3.6))
    axis.plot(series.index.to_timestamp(), series, color=BLUE)
    axis.set(
        title="Écart de taux à dix ans entre la France et l'Allemagne",
        ylabel="Points de pourcentage",
    )
    axis.set_ylim(bottom=min(0, series.min()))
    _save(figure, path)


def replay(history: pd.Series, capital: float, path: Path) -> None:
    """Pertes de marché du bilan actuel, années passées rejouées."""
    figure, axis = plt.subplots(figsize=(8, 4))
    dates = history.index.to_timestamp()
    axis.fill_between(dates, history, 0, where=history > 0, color=ORANGE, alpha=0.5, linewidth=0)
    axis.plot(dates, history, color=INK, linewidth=1.2)
    axis.axhline(capital, color=BLUE, linestyle="--")
    axis.text(
        dates[-1], capital + 18, f"Capital de marché : {capital:.0f} M€", color=BLUE, ha="right"
    )
    axis.set(
        title="Pertes du bilan actuel si le passé se reproduisait",
        xlabel="Fin de la période de douze mois",
        ylabel="Perte de marché, M€",
    )
    _save(figure, path)


def render(
    study: Study,
    standard: StandardResult,
    simulation: Simulation,
    tables: dict[str, pd.DataFrame],
    folder: Path,
) -> None:
    """Écrit toutes les figures."""
    comparison(tables["comparison"], folder / "comparison.png")
    bridge(tables["bridge"], folder / "bridge.png")
    distribution(simulation, standard.bscr, folder / "distribution.png")
    allocation(tables["internal_risks"], folder / "allocation.png")
    copulas(tables["copulas"], folder / "copulas.png")
    rate_shocks(study, folder / "rate_shocks.png")
    sovereign(study, folder / "sovereign.png")

"""Risque de provisionnement à un an (Merz et Wüthrich, 2008) et risque de primes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ReserveRisk:
    """Provision Chain-Ladder et erreurs de prévision."""

    reserve: float
    one_year: float
    ultimate: float


def merz_wuthrich(triangle: np.ndarray) -> ReserveRisk:
    """Écart-type du résultat de liquidation à un an et à l'ultime (Mack) d'un triangle cumulé.

    `triangle` est carré (survenance, développement) ; seule la partie connue est utilisée.
    """
    n = len(triangle)
    known = np.add.outer(np.arange(n), np.arange(n)) < n
    c = np.where(known, triangle, 0.0).astype(float)
    factors, variances, volumes, updated = np.ones(n), np.zeros(n), np.ones(n), np.ones(n)
    for j in range(n - 1):
        rows = n - 1 - j
        volumes[j], updated[j] = c[:rows, j].sum(), c[: rows + 1, j].sum()
        factors[j] = c[:rows, j + 1].sum() / volumes[j]
        if rows > 1:
            links = c[:rows, j + 1] / c[:rows, j]
            variances[j] = (c[:rows, j] * (links - factors[j]) ** 2).sum() / (rows - 1)
    # Extrapolation de Mack pour le dernier facteur, qui n'a qu'une observation.
    if variances[n - 3] > 0 and variances[n - 4] > 0:
        variances[n - 2] = min(variances[n - 3] ** 2 / variances[n - 4], *variances[n - 4 : n - 2])

    last = n - 1 - np.arange(n)
    diagonal = c[np.arange(n), last]
    ultimate = diagonal * np.array([factors[j:].prod() for j in last])
    relative = variances / factors**2
    weight = np.array([c[n - 1 - j, j] / updated[j] for j in range(n)])

    # Termes communs à deux survenances, indexés par le développement atteint.
    estimation = relative / volumes
    year = np.array([estimation[j] + (weight * estimation)[j + 1 :].sum() for j in range(n)])
    full = np.array([estimation[j:].sum() for j in range(n)])
    one_year = total = 0.0
    for i in range(1, n):
        j = last[i]
        one_year += ultimate[i] ** 2 * (relative[j] / diagonal[i] + year[j])
        path = diagonal[i] * np.concatenate([[1.0], np.cumprod(factors[j : n - 1])])[:-1]
        total += ultimate[i] ** 2 * ((relative[j : n - 1] / path).sum() + full[j])
        older = ultimate[1:i].sum()
        # La survenance la plus ancienne fixe le premier terme de la covariance.
        cross = (ultimate[1:i] * year[last[1:i]]).sum(), (ultimate[1:i] * full[last[1:i]]).sum()
        if older > 0:
            one_year += 2 * ultimate[i] * cross[0]
            total += 2 * ultimate[i] * cross[1]
    reserve = float((ultimate - diagonal).sum())
    return ReserveRisk(reserve, float(np.sqrt(one_year)), float(np.sqrt(total)))


def company_risks(squares: pd.DataFrame) -> pd.DataFrame:
    """Coefficients de variation par assureur : provisions à un an et ratio de sinistres.

    Le ratio de sinistres est observé à dix ans. Sa volatilité est mesurée autour d'une tendance
    linéaire, qui représente les évolutions tarifaires prévisibles.
    """
    rows = []
    for (line, company), group in squares.groupby(["line", "company"]):
        paid = group["paid"].to_numpy(dtype=float).reshape(10, 10)
        premium = group["net_premium"].to_numpy(dtype=float).reshape(10, 10)[:, 0]
        known = np.add.outer(np.arange(10), np.arange(10)) < 10
        if premium.min() <= 0 or paid[known].min() <= 0:
            continue
        risk = merz_wuthrich(paid)
        ratio = paid[:, -1] / premium
        years = np.arange(10) - 4.5
        slope = years @ ratio / (years @ years)
        residual = np.sqrt(((ratio - ratio.mean() - slope * years) ** 2).sum() / 8)
        if risk.reserve <= 0:
            continue
        rows.append(
            {
                "line": line,
                "company": company,
                "premium": premium.mean() / 1000,
                "reserve": risk.reserve / 1000,
                "reserve_cv": risk.one_year / risk.reserve,
                "ultimate_cv": risk.ultimate / risk.reserve,
                "premium_cv": residual,
            }
        )
    return pd.DataFrame(rows)

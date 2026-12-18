"""Téléchargement et préparation des données de marché et de sinistres."""

from __future__ import annotations

import io
import logging
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from capeco.config import resolve_path

logger = logging.getLogger(__name__)

HEADERS = {"User-Agent": "capeco/1.0", "Accept": "text/csv, */*"}
SVENSSON = ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]
CAS_COLUMNS = [
    "company",
    "name",
    "accident_year",
    "development_year",
    "lag",
    "incurred",
    "paid",
    "bulk",
    "gross_premium",
    "ceded_premium",
    "net_premium",
    "single",
    "posted_reserve",
]


def _sources(config: dict[str, Any]) -> dict[str, str]:
    options = config["data"]
    ecb, suffix = options["ecb_url"], "?format=csvdata&detail=dataonly"
    sources = {
        "curve.csv": f"{ecb}/YC/B.U2.EUR.4F.G_N_A.SV_C_YM.{'+'.join(SVENSSON)}{suffix}",
        "equity.csv": f"{ecb}/FM/M.U2.EUR.DS.EI.DJES50I.HSTA{suffix}",
        "sovereign.csv": f"{ecb}/IRS/M.FR+DE.L.L40.CI.0000.EUR.N.Z{suffix}",
        "currency.csv": f"{ecb}/EXR/M.USD.EUR.SP00.A{suffix}",
        "corporate.csv": f"{options['fred_url']}?id=BAA10YM,AAA10YM",
        "property.csv": f"{options['eurostat_url']}/prc_hpi_q/Q.TOTAL.I15_Q.EA20?format=SDMX-CSV",
    }
    for line, file in options["cas_files"].items():
        sources[f"{line}.csv"] = f"{options['cas_url']}/{file}"
    return sources


def download(config: dict[str, Any]) -> None:
    """Télécharge les fichiers absents de data/raw."""
    folder = resolve_path(config, "raw")
    for name, url in _sources(config).items():
        target = folder / name
        if target.exists():
            continue
        logger.info("Téléchargement de %s", name)
        request = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(request, timeout=90) as response:
            target.write_bytes(response.read())


def svensson_rates(parameters: np.ndarray, maturities: np.ndarray) -> np.ndarray:
    """Taux zéro-coupon à capitalisation annuelle, de forme (date, maturité).

    `parameters` contient les six paramètres publiés par la BCE (date, 6), en pourcentage pour
    les quatre premiers.
    """
    beta, tau = parameters[:, :4] / 100, parameters[:, 4:]
    x1, x2 = maturities / tau[:, [0]], maturities / tau[:, [1]]
    slope1, slope2 = -np.expm1(-x1) / x1, -np.expm1(-x2) / x2
    continuous = (
        beta[:, [0]]
        + beta[:, [1]] * slope1
        + beta[:, [2]] * (slope1 - np.exp(-x1))
        + beta[:, [3]] * (slope2 - np.exp(-x2))
    )
    return np.expm1(continuous)


def _ecb(path: Path, key: str | None = None) -> pd.DataFrame | pd.Series:
    frame = pd.read_csv(path)
    if key is None:
        return frame.set_index("TIME_PERIOD")["OBS_VALUE"]
    return frame.pivot(index="TIME_PERIOD", columns=key, values="OBS_VALUE")


def build_market(folder: Path, last: pd.Period) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Taux de fin de mois par maturité, et autres séries mensuelles, jusqu'au mois `last`."""
    parameters = _ecb(folder / "curve.csv", "DATA_TYPE_FM")[SVENSSON].dropna()
    parameters.index = pd.to_datetime(parameters.index)
    parameters = parameters.groupby(parameters.index.to_period("M")).last().loc[:last]
    maturities = np.arange(1, 31)
    curve = pd.DataFrame(
        svensson_rates(parameters.to_numpy(), maturities), parameters.index, maturities
    )

    corporate = pd.read_csv(folder / "corporate.csv", index_col=0, na_values=".") / 100
    sovereign = _ecb(folder / "sovereign.csv", "REF_AREA") / 100
    prices = pd.read_csv(folder / "property.csv").set_index("TIME_PERIOD")["OBS_VALUE"]
    prices.index = pd.PeriodIndex(prices.index, freq="Q").asfreq("M", how="end")
    monthly = {
        "equity": _ecb(folder / "equity.csv"),
        "sovereign": sovereign["FR"] - sovereign["DE"],
        "currency": 1 / _ecb(folder / "currency.csv"),
        "corporate": corporate["BAA10YM"],
        "corporate_aaa": corporate["AAA10YM"],
    }
    for series in monthly.values():
        series.index = pd.PeriodIndex(series.index, freq="M")
    market = pd.DataFrame(monthly | {"property": prices}).sort_index()
    return curve, market.loc["1986-12":last]


def build_triangles(folder: Path, lines: list[str]) -> pd.DataFrame:
    """Assemble les carrés complets de dix survenances par dix développements."""
    frames = []
    for line in lines:
        frame = pd.read_csv(io.BytesIO((folder / f"{line}.csv").read_bytes()))
        frame.columns = CAS_COLUMNS
        complete = frame.groupby("company")["lag"].transform("size") == 100
        frames.append(frame[complete].assign(line=line))
    columns = ["line", "company", "accident_year", "lag", "paid", "incurred", "net_premium"]
    return pd.concat(frames)[columns].sort_values(columns[:4], ignore_index=True)


def prepare(config: dict[str, Any]) -> None:
    """Télécharge les sources et écrit les tables préparées."""
    download(config)
    raw, processed = resolve_path(config, "raw"), resolve_path(config, "processed")
    last = pd.Period(str(config["valuation_date"]), freq="M")
    curve, market = build_market(raw, last)
    curve.to_csv(processed / "curve.csv", index_label="month")
    market.to_csv(processed / "market.csv", index_label="month")
    triangles = build_triangles(raw, list(config["data"]["cas_files"]))
    triangles.to_csv(processed / "triangles.csv", index=False)
    logger.info("%d courbes mensuelles, %d mois de marché", len(curve), len(market))


def load(config: dict[str, Any], name: str) -> pd.DataFrame:
    """Charge une table préparée : `curve`, `market` ou `triangles`."""
    path = resolve_path(config, "processed") / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError("Données absentes : lancez d'abord `capeco data`")
    if name == "triangles":
        return pd.read_csv(path)
    frame = pd.read_csv(path, index_col=0)
    frame.index = pd.PeriodIndex(frame.index, freq="M")
    if name == "curve":
        frame.columns = frame.columns.astype(int)
    return frame

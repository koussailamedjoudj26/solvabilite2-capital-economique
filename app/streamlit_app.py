"""Application : effet de la composition du bilan sur le capital requis."""

import copy

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from capeco.capital import summary, value_at_risk
from capeco.config import load_config
from capeco.evaluation import Study, comparison_table, internal_scr
from capeco.internal_model import InternalModel
from capeco.plots import RISK_LABELS
from capeco.portfolio import Company

BLUE, ORANGE = "#257de0", "#f47230"
SIMULATIONS = 20_000
COPULAS = {
    "Student sur les marchés": "grouped",
    "Gaussienne": "gaussian",
    "Student sur tous les risques": "student",
    "Indépendance": "independent",
}


def number(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


@st.cache_resource
def load_study() -> Study | None:
    try:
        return Study.load(load_config())
    except FileNotFoundError:
        return None


@st.cache_data
def compute(equity: int, property_: int, sovereign: int, retention: int, regime: str, copula: str):
    study = load_study()
    config = copy.deepcopy(study.config)
    options = config["company"]
    # Le montant placé ou retiré vient des obligations d'État les mieux notées.
    moved = equity - options["equity_type1"] + property_ - options["property"]
    options["equity_usd"] *= equity / options["equity_type1"]
    options["equity_type1"], options["property"] = equity, property_
    french = options["bonds"]["sovereign_fr"]["amounts"]
    core = options["bonds"]["sovereign_core"]["amounts"]
    total_french, total_core = sum(french.values()), sum(core.values())
    moved += sovereign - total_french
    for amounts, total, target in (
        (french, total_french, sovereign),
        (core, total_core, total_core - moved),
    ):
        for maturity in amounts:
            amounts[maturity] *= target / total
    options["reinsurance"]["storm_retention"] = retention
    company = Company.from_market(config, study.curve, study.market)
    changed = Study(config, study.curve, study.market, company, study.calibration)
    standard = changed.standard(regime)
    simulation = InternalModel(company, study.calibration).simulate(copula, SIMULATIONS)
    capital = value_at_risk(simulation.total)
    return (
        standard,
        internal_scr(changed, standard, capital),
        comparison_table(standard, simulation),
        summary(simulation),
        total_core - moved,
    )


st.set_page_config(page_title="Capital économique", layout="wide")
st.title("Solvabilité II et capital économique")
if load_study() is None:
    st.error("Données absentes : lancez d'abord `capeco data`.")
    st.stop()

with st.sidebar:
    st.header("Bilan, en M€")
    equity = st.slider("Actions de type 1", 100, 500, 300, 20)
    property_ = st.slider("Immobilier", 100, 450, 300, 25)
    sovereign = st.slider("Dette de l'État français", 900, 1500, 1420, 20)
    retention = st.slider("Priorité de la réassurance tempête", 5, 60, 20, 5)
    st.header("Méthode")
    labels = {"current": "Règles actuelles", "review": "Règles du 30 janvier 2027"}
    regime = st.radio("Formule standard", list(labels), format_func=labels.get)
    copula = COPULAS[st.selectbox("Copule du modèle interne", list(COPULAS))]

remaining = 480 - (equity - 300) - (property_ - 300) - (sovereign - 1420)
if remaining < 0:
    st.error("Pas assez d'obligations d'État les mieux notées pour financer ces placements.")
    st.stop()

with st.spinner("Simulation en cours"):
    standard, internal, risks, contributions, core = compute(
        equity, property_, sovereign, retention, regime, copula
    )

columns = st.columns(4)
columns[0].metric("SCR, formule standard", f"{number(standard.scr)} M€")
columns[1].metric("SCR, modèle interne", f"{number(internal['scr'])} M€")
columns[2].metric("Couverture, formule standard", f"{standard.ratio:.0%}".replace("%", " %"))
columns[3].metric("Couverture, modèle interne", f"{internal['ratio']:.0%}".replace("%", " %"))
st.caption(
    f"Les placements sont financés par les autres obligations d'État ({number(core)} M€ restants). "
    f"{number(SIMULATIONS)} simulations : le capital du modèle est connu à 3 % près environ."
)

left, right = st.columns(2)
with left:
    st.subheader("Capital isolé par risque")
    long = risks.rename(columns={"standard": "Formule standard", "internal": "Modèle interne"})
    long = long.melt("risk", ["Formule standard", "Modèle interne"], "Approche", "M€")
    st.altair_chart(
        alt.Chart(long)
        .mark_bar()
        .encode(
            y=alt.Y("risk", title=None, sort=list(risks["risk"])),
            x=alt.X("M€", title="Millions d'euros"),
            yOffset="Approche",
            color=alt.Color(
                "Approche",
                scale=alt.Scale(range=[BLUE, ORANGE]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["risk", "Approche", alt.Tooltip("M€", format=".1f")],
        )
        .properties(height=460),
        width="stretch",
    )
with right:
    st.subheader("Contribution au capital du modèle")
    table = pd.DataFrame(
        {
            "Risque": contributions["risk"].map(RISK_LABELS),
            "Isolé, M€": contributions["standalone"].round(1),
            "Contribution, M€": contributions["contribution"].round(1),
        }
    ).replace({np.nan: None})
    st.dataframe(table, hide_index=True, height=560, width="stretch")

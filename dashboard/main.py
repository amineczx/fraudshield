"""Live fraud monitoring dashboard. Everything goes through the API."""

import os
from datetime import datetime
from pathlib import Path

import altair as alt
import httpx
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8083")
CHARTS = Path(__file__).resolve().parent.parent / "docs" / "ml"
REFRESH_SECONDS = 2.5
WINDOW_MINUTES = 30
ALERT_ROWS = 10
BLUE = "#2a78d6"
RED = "#d03b3b"  # reserved for fraud
STATUSES = {"OPEN": "Ouverte", "CONFIRMED": "Confirmée", "FALSE_POSITIVE": "Faux positif"}


@st.cache_resource
def api() -> httpx.Client:
    return httpx.Client(base_url=API_URL, timeout=5)


def get(path: str, **params):
    response = api().get(path, params=params)
    response.raise_for_status()
    return response.json()


def set_status(alert_id: int, status: str) -> None:
    try:
        api().patch(f"/alerts/{alert_id}", json={"status": status}).raise_for_status()
        st.toast(f"Alerte {alert_id} : {STATUSES[status].lower()}")
    except httpx.HTTPError as error:
        st.toast(f"Alerte {alert_id} non mise à jour : {error}")


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def indicators(stats: dict) -> None:
    latency = stats["avg_latency_ms"]
    values = [
        ("Transactions", f"{stats['total_transactions']:,}".replace(",", " ")),
        ("Fraudes détectées", f"{stats['total_fraud_predicted']:,}".replace(",", " ")),
        ("Taux de fraude", percent(stats["fraud_rate"])),
        ("Montant bloqué", f"{stats['blocked_amount']:,.0f}".replace(",", " ")),
        ("Latence moyenne", "—" if latency is None else f"{latency:.1f} ms"),
        ("Précision en direct", percent(stats["precision"])),
        ("Rappel en direct", percent(stats["recall"])),
    ]
    for row in (values[:5], values[5:]):
        for column, (label, value) in zip(st.columns(5), row):
            column.metric(label, value, border=True)
    st.caption(
        "Montant bloqué : toutes devises confondues, faux positifs exclus. "
        f"Précision et rappel comparés au label du générateur : {stats['true_positives']} "
        f"vraies alertes, {stats['false_positives']} fausses, "
        f"{stats['false_negatives']} fraudes manquées."
    )


def per_minute(series: list[dict]) -> None:
    if not series:
        st.info("Aucune transaction scorée sur la période.")
        return
    data = pd.DataFrame(series)
    data["minute"] = pd.to_datetime(data["minute"], utc=True)
    # Two charts rather than two scales on one: frauds are about 50 times rarer
    for field, title, color in (
        ("transactions", "Transactions par minute (UTC)", BLUE),
        ("frauds", "Fraudes détectées par minute (UTC)", RED),
    ):
        st.markdown(f"**{title}**")
        chart = (
            alt.Chart(data)
            .mark_bar(color=color, cornerRadiusEnd=4)
            .encode(
                x=alt.X("utcyearmonthdatehoursminutes(minute):T", title=None),
                y=alt.Y(f"{field}:Q", title=None, axis=alt.Axis(tickMinStep=1)),
                tooltip=[
                    alt.Tooltip("utchoursminutes(minute):T", title="Minute"),
                    alt.Tooltip(f"{field}:Q", title=title.split(" par")[0]),
                ],
            )
            .properties(height=160)
        )
        st.altair_chart(chart, width="stretch")


def per_country(countries: list[dict]) -> None:
    st.markdown("**Fraudes détectées par pays**")
    if not countries:
        st.info("Aucune donnée.")
        return
    chart = (
        alt.Chart(pd.DataFrame(countries))
        .mark_bar(color=RED, cornerRadiusEnd=4)
        .encode(
            x=alt.X("frauds:Q", title=None, axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("country:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("country:N", title="Pays"),
                alt.Tooltip("frauds:Q", title="Fraudes"),
                alt.Tooltip("transactions:Q", title="Transactions"),
            ],
        )
        .properties(height=alt.Step(22))
    )
    st.altair_chart(chart, width="stretch")


def alert_table(alerts: list[dict]) -> None:
    widths = [1.1, 1.6, 0.7, 4, 1.1, 1, 1]
    for column, title in zip(
        st.columns(widths), ["Heure (UTC)", "Transaction", "Score", "Raisons", "Statut"]
    ):
        column.markdown(f"**{title}**")
    for alert in alerts:
        time, what, score, why, status, confirm, reject = st.columns(widths)
        time.text(datetime.fromisoformat(alert["created_at"]).strftime("%H:%M:%S"))
        what.text(
            f"{alert['client_id']} · {alert['country']}\n"
            f"{alert['amount']:.2f} {alert['currency']}\n{alert['merchant']}"
        )
        score.text(f"{alert['score']:.2f}")
        why.text("\n".join(f"• {r['description']}" for r in alert["reasons"]))
        status.text(STATUSES[alert["status"]])
        # Callbacks still run if newer alerts push this row out of the table
        confirm.button(
            "Confirmer",
            key=f"confirm-{alert['id']}",
            on_click=set_status,
            args=(alert["id"], "CONFIRMED"),
            disabled=alert["status"] == "CONFIRMED",
        )
        reject.button(
            "Faux positif",
            key=f"reject-{alert['id']}",
            on_click=set_status,
            args=(alert["id"], "FALSE_POSITIVE"),
            disabled=alert["status"] == "FALSE_POSITIVE",
        )


@st.fragment(run_every=REFRESH_SECONDS)
def live() -> None:
    try:
        indicators(get("/stats/summary"))
        left, right = st.columns([2, 1])
        with left:
            per_minute(get("/stats/timeseries", minutes=WINDOW_MINUTES))
        with right:
            per_country(get("/stats/countries"))
        st.subheader("Dernières alertes")
        choice = st.radio(
            "Statut",
            [None, *STATUSES],
            format_func=lambda s: STATUSES.get(s, "Toutes"),
            horizontal=True,
        )
        params = {"page_size": ALERT_ROWS} | ({"status": choice} if choice else {})
        page = get("/alerts", **params)
        st.caption(f"{len(page['items'])} affichées sur {page['total']}")
        alert_table(page["items"])
    except httpx.HTTPError as error:
        st.error(f"API injoignable : {error}")


def model_tab() -> None:
    try:
        info = get("/model/info")
    except httpx.HTTPError as error:
        st.error(f"Informations du modèle indisponibles : {error}")
    else:
        st.caption(
            f"Version {info['version']} · entraîné le {info['trained_at'][:10]} · "
            f"seuil {info['threshold']:.3f}"
        )
        names = {"precision": "Précision", "recall": "Rappel", "f1": "F1", "roc_auc": "ROC AUC"}
        table = {
            model: {label: f"{values[key]:.3f}" for key, label in names.items()}
            for model, values in info["metrics"].items()
            if isinstance(values, dict) and "precision" in values
        }
        st.markdown("**Métriques sur le jeu de test**")
        st.table(pd.DataFrame(table).T)
    st.caption(
        "Les métriques sont celles du modèle en service. Les graphiques viennent de docs/ml/, "
        "produits par un autre entraînement : de petits écarts sont possibles."
    )
    images = sorted(CHARTS.glob("*.png"))
    for start in range(0, len(images), 2):
        for column, image in zip(st.columns(2), images[start : start + 2]):
            column.image(str(image), width="stretch")


st.set_page_config(page_title="FraudShield", page_icon="🛡️", layout="wide")
st.title("FraudShield")
live_tab, model_info_tab = st.tabs(["En direct", "Modèle"])
with live_tab:
    live()
with model_info_tab:
    model_tab()

"""Streamlit dashboard for purchase-intent analytics."""

import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import load_settings  # noqa: E402
from src.data.loader import load_sessions  # noqa: E402
from src.features.engineering import engineer_features  # noqa: E402


@st.cache_data
def get_data() -> pd.DataFrame:
    settings = load_settings()
    return engineer_features(load_sessions(settings.paths.data))


@st.cache_data
def get_metrics() -> dict:
    path = Path("models/metrics.json")
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


st.set_page_config(
    page_title="Purchase Intent XAI",
    page_icon="🛒",
    layout="wide",
)

st.markdown(
    """
    <style>
    html, body,
    .stApp,
    [data-testid="stApp"],
    [data-testid="stAppViewContainer"],
    [data-testid="stAppViewBlockContainer"],
    [data-testid="stMainBlockContainer"] {
        background: linear-gradient(
            135deg,
            #edf5f1 0%,
            #dfece6 55%,
            #f5f1e8 100%
        ) !important;
    }
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(
            135deg,
            #edf5f1 0%,
            #dfece6 55%,
            #f5f1e8 100%
        ) !important;
    }
    [data-testid="stHeader"] { background: rgba(0,0,0,0); }
    [data-testid="stSidebar"] { background: #18332f; }
    [data-testid="stSidebar"] * {
        color: #18332f !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #18332f !important;
        font-weight: 700;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        background: #f7faf8;
        color: #18332f !important;
        border: 1px solid #cfe0d8;
        border-radius: 10px;
        padding: 8px 10px;
        margin: 3px 0;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: #e8f1ed;
        border-color: #75ab9a;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: #23856f;
        border-color: #23856f;
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] [role="radio"] {
        accent-color: #23856f;
    }
    [data-testid="stSidebarCollapseButton"],
    [data-testid="stSidebarCollapseButton"] *,
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stSidebarCollapsedControl"] *,
    button[title*="sidebar"],
    button[aria-label*="sidebar"] {
        color: #18332f !important;
        fill: #18332f !important;
        stroke: #18332f !important;
        background: #ffffff !important;
        border: 1px solid #cfe0d8 !important;
        border-radius: 8px !important;
    }
    .hero {
        padding: 1.25rem 1.5rem;
        border-radius: 16px;
        color: white;
        background: linear-gradient(120deg, #176b5b, #23856f 55%, #d39a5a);
        margin-bottom: 1rem;
        box-shadow: 0 10px 30px rgba(37,99,235,.16);
    }
    .hero h1 { margin: 0; font-size: 2rem; }
    .hero p { margin: .35rem 0 0; opacity: .92; }
    [data-testid="stHeading"],
    [data-testid="stHeading"] h1,
    [data-testid="stHeading"] h2,
    [data-testid="stHeading"] h3,
    .stApp h1,
    .stApp h2,
    .stApp h3 {
        color: #18332f !important;
    }
    [data-testid="stSubheader"],
    [data-testid="stSubheader"] *,
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stFormSubmitButton"] button,
    .stForm label,
    .stForm [data-testid="stMarkdownContainer"] p {
        color: #18332f !important;
    }
    [data-testid="stWidgetLabel"] p {
        font-weight: 700;
        font-size: 0.92rem;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #ffffff 0%, #f3f7f5 100%);
        border: 1px solid #cfe0d8;
        border-radius: 14px;
        padding: 16px;
        box-shadow: 0 6px 18px rgba(23,107,91,.10);
    }
    div[data-testid="stMetric"] label {
        color: #557068 !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #176b5b !important;
        font-weight: 700;
    }
    div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
        color: #6f7f79 !important;
    }
    .insight {
        background: white;
        border-left: 5px solid #23856f;
        border-radius: 10px;
        padding: 12px 16px;
        margin: 8px 0;
        color: #334155;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>Purchase Intent Intelligence</h1>
      <p>E-commerce conversion prediction · Explainable AI · Real-time decision
      support</p>
    </div>
    """,
    unsafe_allow_html=True,
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Live Session Scoring",
        "Funnel & Cohorts",
        "Model Comparison",
        "Explainability",
        "Performance",
    ],
)

frame = get_data()
positive_rate = frame["Converted"].mean()
metrics = get_metrics()

if page == "Overview":
    st.subheader("Executive overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sessions analysed", f"{len(frame):,}")
    c2.metric("Purchase rate", f"{positive_rate:.1%}")
    c3.metric("Winning model", metrics.get("winner", "CatBoost").title())
    c4.metric("Engineered behaviours", "4")

    left, right = st.columns([1.6, 1])
    with left:
        fig = px.histogram(
            frame,
            x="PageValues",
            color="Converted",
            nbins=50,
            barmode="overlay",
            opacity=0.72,
            color_discrete_map={0: "#adb8b4", 1: "#23856f"},
            title="Page values by purchase outcome",
        )
        fig.update_layout(template="plotly_white", height=430)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        counts = (
            frame["Converted"]
            .value_counts()
            .rename(index={0: "No purchase", 1: "Purchase"})
        )
        fig = px.pie(
            names=counts.index,
            values=counts.values,
            hole=0.68,
            title="Session conversion mix",
            color=counts.index,
            color_discrete_map={"No purchase": "#d4ddd9", "Purchase": "#23856f"},
        )
        fig.update_layout(template="plotly_white", height=430)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        '<div class="insight"><b>Key insight:</b> PageValues separates purchase '
        "sessions strongly, making deployment-time availability especially "
        "important.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="insight"><b>Operating principle:</b> This project foregrounds '
        "PR-AUC and buying-class recall rather than misleading accuracy.</div>",
        unsafe_allow_html=True,
    )

elif page == "Live Session Scoring":
    st.subheader("Real-time session score")
    with st.form("session_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            administrative = st.number_input("Administrative pages", 0, 50, 2)
            administrative_duration = st.number_input(
                "Administrative duration", 0.0, 10000.0, 120.0
            )
            informational = st.number_input("Informational pages", 0, 50, 1)
            informational_duration = st.number_input(
                "Informational duration", 0.0, 10000.0, 80.0
            )
        with c2:
            product = st.number_input("Product pages", 0, 200, 20)
            product_duration = st.number_input("Product duration", 0.0, 30000.0, 1800.0)
            bounce = st.slider("Bounce rate", 0.0, 1.0, 0.02)
            exit = st.slider("Exit rate", 0.0, 1.0, 0.03)
        with c3:
            page_values = st.number_input("Page values", 0.0, 1000.0, 25.0)
            special_day = st.slider("Special day", 0.0, 1.0, 0.0)
            month = st.selectbox("Month", sorted(frame["Month"].astype(str).unique()))
            visitor = st.selectbox(
                "Visitor type", ["Returning_Visitor", "New_Visitor", "Other"]
            )
        c4, c5, c6 = st.columns(3)
        with c4:
            os_id = st.number_input("Operating system ID", 1, 20, 2)
        with c5:
            browser = st.number_input("Browser ID", 1, 30, 2)
            region = st.number_input("Region", 1, 20, 1)
        with c6:
            traffic = st.number_input("Traffic type", 1, 30, 2)
            weekend = st.checkbox("Weekend")
        submit = st.form_submit_button(
            "Calculate purchase probability", use_container_width=True
        )

    if submit:
        payload = {
            "Administrative": administrative,
            "Administrative_Duration": administrative_duration,
            "Informational": informational,
            "Informational_Duration": informational_duration,
            "ProductRelated": product,
            "ProductRelated_Duration": product_duration,
            "BounceRates": bounce,
            "ExitRates": exit,
            "PageValues": page_values,
            "SpecialDay": special_day,
            "Month": month,
            "OperatingSystems": os_id,
            "Browser": browser,
            "Region": region,
            "TrafficType": traffic,
            "VisitorType": visitor,
            "Weekend": weekend,
        }
        try:
            api_url = os.getenv("PURCHASE_INTENT_API_URL", "http://localhost:8000")
            response = requests.post(f"{api_url}/predict", json=payload, timeout=20)
            response.raise_for_status()
            result = response.json()
            probability = result["conversion_probability"]

            left, right = st.columns([1, 1.4])
            with left:
                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=probability * 100,
                        number={"suffix": "%"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#23856f"},
                            "steps": [
                                {"range": [0, 25], "color": "#e2e8f0"},
                                {"range": [25, 60], "color": "#b9d7cd"},
                                {"range": [60, 100], "color": "#75ab9a"},
                            ],
                        },
                    )
                )
                gauge.update_layout(height=300, margin=dict(l=20, r=20, t=30, b=20))
                st.plotly_chart(gauge, use_container_width=True)
            with right:
                st.success(f"Decision: **{result['prediction']}**")
                st.metric("Conversion probability", f"{probability:.1%}")
                st.caption(
                    f"Confidence: {result['confidence']} "
                    f"| Decision threshold: {result['threshold']:.3f}"
                )
                contributors = pd.DataFrame(result["top_contributing_features"])
                if not contributors.empty:
                    st.dataframe(contributors, use_container_width=True)
        except requests.RequestException as exc:
            st.error(f"API unavailable: {exc}")

elif page == "Funnel & Cohorts":
    st.subheader("Funnel and visitor cohorts")
    month_chart = (
        frame.groupby(["Month", "Converted"]).size().reset_index(name="Sessions")
    )
    fig = px.bar(
        month_chart,
        x="Month",
        y="Sessions",
        color="Converted",
        barmode="group",
        title="Session volume and outcomes by month",
        color_discrete_map={0: "#adb8b4", 1: "#23856f"},
    )
    fig.update_layout(template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        cohort = (
            frame.groupby("VisitorType")["Converted"]
            .mean()
            .reset_index(name="Conversion rate")
        )
        fig = px.bar(
            cohort,
            x="VisitorType",
            y="Conversion rate",
            text_auto=".1%",
            title="Conversion rate by visitor type",
            color="Conversion rate",
            color_continuous_scale=["#e8efec", "#75ab9a", "#176b5b"],
        )
        fig.update_layout(template="plotly_white", yaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        weekend = (
            frame.groupby("Weekend")["Converted"]
            .mean()
            .reset_index(name="Conversion rate")
        )
        weekend["Weekend"] = weekend["Weekend"].map({False: "Weekday", True: "Weekend"})
        fig = px.bar(
            weekend,
            x="Weekend",
            y="Conversion rate",
            text_auto=".1%",
            title="Conversion rate by calendar context",
            color="Conversion rate",
            color_continuous_scale=["#edf1ef", "#75ab9a", "#176b5b"],
        )
        fig.update_layout(template="plotly_white", yaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)

elif page == "Model Comparison":
    st.subheader("Cross-validated model comparison")
    if not metrics:
        st.info("Run `python scripts/train.py` to generate model metrics.")
    else:
        rows = [{"Model": name, **values} for name, values in metrics["models"].items()]
        comparison = pd.DataFrame(rows)
        display_columns = [
            "Model",
            "test_average_precision",
            "test_recall",
            "test_precision",
            "test_f1",
            "test_roc_auc",
        ]
        st.dataframe(
            comparison[display_columns].style.format(
                subset=display_columns[1:], formatter="{:.3f}"
            ),
            use_container_width=True,
        )
        fig = px.bar(
            comparison,
            x="Model",
            y=["test_average_precision", "test_recall"],
            barmode="group",
            title="Primary minority-class metrics",
        )
        fig.update_layout(template="plotly_white", yaxis_range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)

elif page == "Explainability":
    st.subheader("Global and local explainability")
    st.markdown(
        '<div class="insight"><b>SHAP:</b> Shows direction and magnitude of '
        "behavioural contributions for every scoring result.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="insight"><b>LIME:</b> Provides an independent local explanation '
        "for a single session through `ExplanationService.lime_explanation`.</div>",
        unsafe_allow_html=True,
    )
    fig = px.scatter(
        frame.sample(min(2500, len(frame)), random_state=42),
        x="ExitRates",
        y="PageValues",
        color="Converted",
        size="ProductRelated",
        hover_data=["VisitorType", "Month"],
        title="Behaviour space: exit rate, page value, and purchase outcome",
        color_discrete_map={0: "#adb8b4", 1: "#23856f"},
    )
    fig.update_layout(template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

else:
    st.subheader("Decision performance")
    if not metrics:
        st.info("No trained metrics found.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Selected model", metrics["winner"].title())
        c2.metric("Value threshold", f"{metrics['threshold']:.3f}")
        winner_metrics = metrics["models"][metrics["winner"]]
        c3.metric(
            "PR-AUC",
            f"{winner_metrics['test_average_precision']:.3f}",
        )

        matrix = winner_metrics["test_confusion_matrix"]
        fig = px.imshow(
            matrix,
            text_auto=True,
            labels={"x": "Predicted", "y": "Actual", "color": "Sessions"},
            x=["No purchase", "Purchase"],
            y=["No purchase", "Purchase"],
            title="Held-out confusion matrix",
            color_continuous_scale=["#edf1ef", "#75ab9a", "#176b5b"],
        )
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

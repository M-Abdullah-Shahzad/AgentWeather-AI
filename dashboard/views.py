"""Dashboard page renderers."""

import logging

import numpy as np
import pandas as pd
import streamlit as st

from dashboard import data
from dashboard.assistant import answer_weather_question

log = logging.getLogger(__name__)

UNITS = {
    "aqi": "US AQI",
    "temperature_c": "°C",
    "precip_mm": "mm/h",
    "rain_probability": "probability",
    "humidity_pct": "%",
    "uv_index": "index",
    "wind_speed_ms": "m/s",
    "wind_dir_deg": "°",
}


def _load(loader, label: str):
    try:
        return loader()
    except Exception as exc:
        log.error("%s could not be loaded (%s)", label, type(exc).__name__)
        st.error(f"{label} is unavailable ({type(exc).__name__}).")
        return None


def _frame(rows) -> pd.DataFrame:
    return pd.DataFrame(rows or [])


def _metric_chart(
    frame: pd.DataFrame,
    x: str,
    y: str,
    alt: str,
    *,
    bar: bool = False,
    horizontal: bool = False,
) -> None:
    series = "bar" if bar else "line"
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": frame},
            "xAxis": {
                "type": "value" if horizontal else ("category" if bar else "time")
            },
            "yAxis": {"type": "category" if horizontal else "value"},
            "dataZoom": [] if bar else [{"type": "inside"}, {"type": "slider"}],
            "series": [
                {
                    "type": series,
                    "showSymbol": bar,
                    "encode": {"x": x, "y": y},
                    "label": {"show": horizontal},
                }
            ],
        },
        alt=alt,
    )


def render_forecast() -> None:
    st.header("24-hour forecast")
    rows = _load(data.load_forecasts, "Forecast ledger")
    if rows is None:
        return
    forecasts = _frame(rows)
    if forecasts.empty:
        st.info("No forecasts have been saved yet.")
        return
    forecasts["target_ts"] = pd.to_datetime(forecasts["target_ts"], utc=True)
    metrics = sorted(forecasts["metric"].dropna().unique().tolist())
    with st.container(horizontal=True):
        for metric in metrics:
            selected = forecasts[forecasts["metric"] == metric].sort_values("target_ts")
            latest = selected.iloc[-1]
            st.metric(
                f"Latest {metric}",
                f"{latest['value']:g} {UNITS.get(metric, '')}".strip(),
                border=True,
                help=f"Latest of {selected['horizon'].nunique()} forecast hours.",
            )
    columns = st.columns(2)
    for index, metric in enumerate(metrics):
        selected = forecasts[forecasts["metric"] == metric].sort_values("target_ts")
        chart = selected[["target_ts", "value"]].reset_index(drop=True)
        with columns[index % len(columns)], st.container(border=True):
            st.subheader(metric.replace("_", " ").title())
            st.caption(
                f"{selected['horizon'].nunique()} forecast hours · "
                f"{selected.iloc[-1]['model']} version "
                f"{selected.iloc[-1]['model_version']}"
            )
            _metric_chart(
                chart,
                "target_ts",
                "value",
                f"{metric} forecast values over the next 24 hours in UTC",
            )
    report = _load(data.load_latest_report, "Latest weather report")
    if report is not None and report.get("text"):
        with st.container(border=True):
            st.subheader("Weather report")
            st.write(report["text"])
            st.caption(
                f"Generated {report['created_at']} · "
                f"{'deterministic fallback' if report['fallback'] else report['model']}"
            )


def render_agent_activity() -> None:
    st.header("Agent activity")
    alerts = _load(data.load_alerts, "Weather alerts")
    calls = _load(data.load_agent_calls, "Agent call log")
    failures = _load(data.load_agent_failures, "Agent failure log")
    if alerts is None or calls is None or failures is None:
        return
    alert_frame, call_frame, failure_frame = map(_frame, (alerts, calls, failures))
    average_latency = call_frame["latency_ms"].mean() if not call_frame.empty else None
    with st.container(horizontal=True):
        st.metric("Active alerts", len(alert_frame), border=True)
        st.metric(
            "Recorded agent calls",
            len(call_frame),
            border=True,
        )
        st.metric(
            "Mean LLM latency",
            f"{average_latency:.0f} ms" if average_latency is not None else "—",
            border=True,
        )
        st.metric("Failed provider attempts", len(failure_frame), border=True)

    st.subheader("Alerts by audience")
    if alert_frame.empty:
        st.info("No alerts have been recorded.")
    else:
        audiences = ["All audiences", *sorted(alert_frame["audience"].unique())]
        audience = st.selectbox("Audience", audiences, key="alert_audience")
        visible = (
            alert_frame
            if audience == "All audiences"
            else alert_frame[alert_frame["audience"] == audience]
        )
        st.dataframe(
            visible.sort_values("created_at", ascending=False),
            hide_index=True,
            alt="Weather alerts by audience, severity, and creation time",
        )
    if not failure_frame.empty:
        st.subheader("Recent provider failures")
        st.dataframe(
            failure_frame.sort_values("failed_at", ascending=False),
            hide_index=True,
            alt="Recent AI provider failures and whether a fallback was used",
        )


def render_eda() -> None:
    st.header("Exploratory data analysis")
    days = st.selectbox("History window", [7, 30, 90], index=1, key="eda_days")
    frame = _load(lambda: data.load_features(days), "Weather feature history")
    if frame is None:
        return
    if frame.empty:
        st.info("No feature rows are available in the selected history window.")
        return
    if "ts" in frame:
        frame = frame.sort_values("ts")
    metrics = [name for name in UNITS if name in frame.columns]
    if not metrics:
        st.warning("No forecast metric columns are present in the feature history.")
        return

    with st.container(horizontal=True):
        st.metric("Feature rows", len(frame), border=True)
        if "window_missing_hours" in frame:
            st.metric(
                "Latest missing hours",
                int(frame["window_missing_hours"].iloc[-1]),
                border=True,
            )
        if "window_complete" in frame:
            completeness = 100 * frame["window_complete"].mean()
            st.metric("Complete windows", f"{completeness:.1f}%", border=True)

    metric = st.selectbox("Analyze metric", metrics, key="eda_metric")
    clean = frame[["ts", metric]].dropna().copy()
    if clean.empty:
        st.info(f"No non-missing {metric} values are available in this window.")
        return
    if "ts" in clean:
        clean["ts"] = pd.to_datetime(clean["ts"], utc=True)
        daily = (
            clean.set_index("ts")[metric]
            .resample("1D")
            .mean()
            .dropna()
            .rename("daily_mean")
            .reset_index()
        )
        if not daily.empty:
            with st.container(border=True):
                st.subheader("Daily trend")
                _metric_chart(
                    daily,
                    "ts",
                    "daily_mean",
                    f"Daily average {metric} across the selected history window",
                )

    histogram = pd.cut(clean[metric], bins=min(20, max(1, clean[metric].nunique())))
    distribution = (
        histogram.value_counts(sort=False)
        .rename_axis("range")
        .rename("observations")
        .reset_index()
    )
    distribution["range"] = distribution["range"].astype(str)
    with st.container(border=True):
        st.subheader("Value distribution")
        _metric_chart(
            distribution,
            "range",
            "observations",
            f"Distribution of {metric} values",
            bar=True,
        )

    correlation_columns = [name for name in metrics if name in frame]
    correlations = (
        frame[correlation_columns]
        .corr(numeric_only=True)[metric]
        .drop(labels=[metric], errors="ignore")
        .dropna()
        .rename("correlation")
        .rename_axis("feature")
        .reset_index()
    )
    if not correlations.empty:
        correlations["feature"] = correlations["feature"].astype(str)
        correlations["correlation"] = correlations["correlation"].round(3)
        with st.container(border=True):
            st.subheader(f"Correlation with {metric}")
            _metric_chart(
                correlations,
                "correlation",
                "feature",
                f"Correlation of other weather measures with {metric}",
                bar=True,
                horizontal=True,
            )

    missingness = (
        frame[metrics]
        .isna()
        .mean()
        .mul(100)
        .rename("missing_pct")
        .rename_axis("feature")
        .reset_index()
        .sort_values("missing_pct", ascending=False)
    )
    if missingness["missing_pct"].gt(0).any():
        missingness["feature"] = missingness["feature"].astype(str)
        with st.container(border=True):
            st.subheader("Missing values by measure")
            _metric_chart(
                missingness,
                "missing_pct",
                "feature",
                "Percentage of missing values in each weather measure",
                bar=True,
                horizontal=True,
            )

    if "window_missing_hours" in frame and "ts" in frame:
        missing = frame[["ts", "window_missing_hours"]].copy()
        missing["ts"] = pd.to_datetime(missing["ts"], utc=True)
        with st.container(border=True):
            st.subheader("Missing-hour history")
            _metric_chart(
                missing,
                "ts",
                "window_missing_hours",
                "Missing hours in the feature window over time",
            )


def render_explainability() -> None:
    st.header("Forecast explainability")
    explanations = _load(data.load_explanations, "SHAP explanation artifacts")
    if explanations is None:
        return
    if not explanations:
        st.info("No SHAP artifacts are available for the latest training run.")
        return
    targets = sorted({str(item.get("target")) for item in explanations})
    target = st.selectbox("Explained forecast", targets, key="shap_target")
    explanation = next(item for item in explanations if str(item.get("target")) == target)
    values = np.asarray(explanation["shap_values"], dtype=float)
    feature_names = explanation["feature_names"]
    if values.ndim == 1:
        importance = np.abs(values)
    else:
        importance = np.abs(values).reshape(-1, values.shape[-1]).mean(axis=0)
    if len(feature_names) != len(importance):
        st.error("SHAP artifact feature names do not match its values.")
        return
    contributions = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": importance}
    ).nlargest(15, "mean_abs_shap")
    st.caption(
        f"{explanation['model']} · {explanation.get('horizon_hours', 24)}-hour horizon · "
        f"{explanation.get('output_semantics', 'model output')}"
    )
    _metric_chart(
        contributions,
        "mean_abs_shap",
        "feature",
        f"Most influential model inputs for the {target} forecast",
        bar=True,
    )
    with st.expander("Explanation details"):
        st.dataframe(
            contributions,
            hide_index=True,
            alt=f"SHAP contribution strengths for {target} forecast inputs",
        )


def render_monitoring() -> None:
    st.header("Monitoring")
    drift = _load(data.load_drift_events, "Drift events")
    reports = _load(data.load_model_reports, "Training metrics")
    failures = _load(data.load_agent_failures, "Agent failure log")
    if drift is None or reports is None or failures is None:
        return
    drift_frame, report_frame, failure_frame = map(_frame, (drift, reports, failures))
    with st.container(horizontal=True):
        st.metric("Drift events", len(drift_frame), border=True)
        st.metric("Training evaluations", len(report_frame), border=True)
        st.metric("Provider failures", len(failure_frame), border=True)

    if drift_frame.empty:
        st.info("No drift events have been recorded.")
    else:
        st.subheader("Drift score and threshold")
        drift_frame["observed_at"] = pd.to_datetime(drift_frame["observed_at"], utc=True)
        drift_frame["score"] = pd.to_numeric(drift_frame["score"], errors="coerce")
        drift_frame["threshold"] = pd.to_numeric(drift_frame["threshold"], errors="coerce")
        chart = (
            drift_frame.sort_values("observed_at")
            .tail(200)[["observed_at", "score", "threshold"]]
            .reset_index(drop=True)
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {},
                "dataset": {"source": chart},
                "xAxis": {"type": "time"},
                "yAxis": {"type": "value"},
                "series": [
                    {
                        "type": "line",
                        "showSymbol": False,
                        "encode": {"x": "observed_at", "y": "score"},
                    },
                    {
                        "type": "line",
                        "showSymbol": False,
                        "encode": {"x": "observed_at", "y": "threshold"},
                    },
                ],
            },
            alt="Recorded drift scores compared with their configured thresholds",
        )
        st.dataframe(
            drift_frame.sort_values("observed_at", ascending=False),
            hide_index=True,
            alt="Recent drift events, thresholds, and actions taken",
        )

    if not report_frame.empty:
        st.subheader("Model evaluation history")
        report_frame["rmse"] = pd.to_numeric(report_frame["rmse"], errors="coerce")
        report_frame["baseline_rmse"] = pd.to_numeric(
            report_frame["baseline_rmse"], errors="coerce"
        )
        targets = sorted(report_frame["target"].dropna().unique())
        target = st.selectbox("Evaluation target", targets, key="monitor_target")
        chart = report_frame[report_frame["target"] == target].sort_values("run_id")
        chart = chart.dropna(subset=["rmse"]).tail(500).reset_index(drop=True)
        if not chart.empty:
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "legend": {},
                    "dataset": {
                        "source": chart[["run_id", "rmse", "baseline_rmse"]]
                    },
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "RMSE"},
                    "series": [
                        {
                            "type": "line",
                            "encode": {"x": "run_id", "y": "rmse"},
                            "name": "Selected model",
                        },
                        {
                            "type": "line",
                            "encode": {"x": "run_id", "y": "baseline_rmse"},
                            "name": "Persistence baseline",
                        },
                    ],
                },
                alt=f"Test RMSE for {target} compared with persistence across training runs",
            )
        st.dataframe(
            report_frame.sort_values(["run_id", "target"], ascending=False),
            hide_index=True,
            alt="Test evaluation metrics for every saved training run and target",
        )
    else:
        st.info("No local training report artifacts are available.")

    if not failure_frame.empty:
        st.subheader("Failed LLM attempts")
        st.dataframe(
            failure_frame.sort_values("failed_at", ascending=False),
            hide_index=True,
            alt="Failed language-model attempts and fallback status",
        )


def render_assistant() -> None:
    st.header("Weather assistant")
    st.caption("Answers are grounded in the saved forecast, alert, and report data.")
    if "weather_chat" not in st.session_state:
        st.session_state["weather_chat"] = []

    for message in st.session_state["weather_chat"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask about the next 24-hour weather or air-quality forecast", max_chars=1000
    )
    if question:
        forecasts = _load(data.load_forecasts, "Forecast ledger")
        alerts = _load(data.load_alerts, "Weather alerts")
        report = _load(data.load_latest_report, "Latest weather report")
        if forecasts is None or alerts is None:
            return
        st.session_state["weather_chat"].append({"role": "user", "content": question})
        answer = answer_weather_question(question, forecasts, alerts, report)
        st.session_state["weather_chat"].append({"role": "assistant", "content": answer})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            st.markdown(answer)

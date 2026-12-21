"""Exploratory analysis of the observations the models learn from."""

import pandas as pd
import streamlit as st

from dashboard import data, ui

MEASURES = ["aqi", "temperature_c", "precip_mm", "humidity_pct", "uv_index", "wind_speed_ms"]
RELATED = {
    **{metric: ui.METRIC_NAMES[metric] for metric in MEASURES},
    "pressure_hpa": "Pressure",
    "pm2_5": "PM2.5",
}


def summary(values: pd.Series, metric: str) -> None:
    with st.grid(4, min_column_width=160):
        st.metric("Average", ui.format_value(metric, values.mean()), border=True)
        st.metric("Lowest", ui.format_value(metric, values.min()), border=True)
        st.metric("Highest", ui.format_value(metric, values.max()), border=True)
        st.metric("Hours observed", f"{len(values):,}", border=True)


def daily_card(values: pd.DataFrame, metric: str) -> None:
    daily = values.groupby(values["local"].dt.date)[metric].mean()
    # Days without data stay on the axis as a break in the line
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max()).date)
    name = ui.METRIC_NAMES[metric]
    with ui.card("Daily average"):
        ui.line_chart(
            pd.DataFrame({"day": [f"{d:%d %b}" for d in daily.index], "value": daily.to_numpy()}),
            "day",
            "value",
            f"{name}, daily average",
            name=name,
            unit=ui.METRIC_UNITS[metric],
            limits=ui.alert_limits(metric),
        )


def typical_day_card(values: pd.DataFrame, metric: str) -> None:
    by_hour = values.groupby(values["local"].dt.hour)[metric].mean()
    name = ui.METRIC_NAMES[metric]
    with ui.card("Typical day", "Average for each hour of the day."):
        ui.line_chart(
            pd.DataFrame(
                {"hour": [f"{h:02d}:00" for h in by_hour.index], "value": by_hour.to_numpy()}
            ),
            "hour",
            "value",
            f"{name}, average by hour of day",
            name=name,
            unit=ui.METRIC_UNITS[metric],
        )


def distribution_card(values: pd.Series, name: str) -> None:
    counts = pd.cut(values, bins=min(10, max(1, values.nunique()))).value_counts(sort=False)
    floor = 0 if values.min() >= 0 else float("-inf")  # pd.cut starts just below the minimum
    labels = [f"{max(i.left, floor):.3g} to {i.right:.3g}" for i in counts.index]
    with ui.card("Distribution", "How many hours fell in each range."):
        ui.bar_chart(
            pd.DataFrame({"range": labels, "hours": counts.to_numpy()}),
            "range",
            "hours",
            f"{name}, number of hours in each range",
            name="Hours",
            number_format="%,d",
        )


def related_card(frame: pd.DataFrame, metric: str) -> None:
    others = [c for c in RELATED if c in frame and c != metric and frame[c].nunique() > 1]
    related = frame[others].corrwith(frame[metric]).dropna()
    if related.empty:
        return
    related = related.reindex(related.abs().sort_values(ascending=False).index)
    with ui.card(
        "Related measures",
        "Correlation from -1 (opposite) to 1 (together). It does not show cause.",
    ):
        ui.bar_chart(
            pd.DataFrame({"measure": related.index.map(RELATED), "value": related.to_numpy()}),
            "measure",
            "value",
            f"Correlation of other measures with {ui.METRIC_NAMES[metric]}",
            name="Correlation",
            horizontal=True,
        )


ui.header("History", "Patterns in the observations that the forecasts are built on.")
with st.container(horizontal=True, vertical_alignment="top"):
    metric = st.selectbox(
        "Measure", MEASURES, format_func=ui.METRIC_NAMES.get, key="eda_metric", width=260
    )
    days = st.segmented_control(
        "Period",
        [7, 30, 90, 365],
        default=30,
        required=True,
        format_func=lambda d: "1 year" if d == 365 else f"{d} days",
        key="eda_days",
    )
frame = ui.load(lambda: data.load_features(days), "Observations")
if frame is not None:
    if metric not in frame or frame[metric].dropna().empty:
        ui.empty("There are no observations in this period.", "python -m agentweather.cli ingest")
    else:
        frame = frame.sort_values("ts")
        values = frame.dropna(subset=[metric])
        values = values.assign(local=ui.local(values["ts"]))
        summary(values[metric], metric)
        if len(values) < 0.95 * days * 24:
            st.caption(
                f":material/info: {len(values):,} of {days * 24:,} hours are available. The "
                "rest were not collected."
            )
        daily_card(values, metric)
        left, right = st.columns(2)
        with left:
            typical_day_card(values, metric)
        with right:
            distribution_card(values[metric], ui.METRIC_NAMES[metric])
        related_card(frame, metric)

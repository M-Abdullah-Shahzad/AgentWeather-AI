"""Home page: the next 24 hours, active alerts and the written report."""

import pandas as pd
import streamlit as st

from agentweather.agents.rules import DRY_BELOW
from agentweather.config import get_settings
from dashboard import data, ui

STALE_AFTER_HOURS = 3
HOUR = pd.Timedelta(1, unit="h")


def alerts_card() -> None:
    with ui.card("Active alerts"):
        alerts = ui.load(data.load_active_alerts, "Alerts")
        if alerts is None:
            return
        if not alerts:
            st.markdown(":green-badge[:material/check_circle: No active alerts]")
            st.caption("No hazard threshold is reached in this forecast.")
            return
        for rule in dict.fromkeys(row["rule_id"] for row in alerts):
            rows = [row for row in alerts if row["rule_id"] == rule]
            shown = next((r for r in rows if r["audience"] == "public"), rows[0])
            st.markdown(
                f"{ui.level_badge(shown['level'])} **{ui.RULE_NAMES.get(rule, rule)}**  \n"
                f"{shown['message']}"
            )
        st.page_link(
            "app_pages/alerts.py",
            label="See alerts by audience",
            icon=":material/arrow_forward:",
        )


def report_card() -> None:
    with ui.card("Weather report"):
        report = ui.load(data.load_latest_report, "Weather report")
        if not report:
            st.caption("The report agent has not written a report yet.")
            return
        st.markdown(report["text"])
        author = "standard template" if report["fallback"] else report["model"]
        st.caption(f"{ui.local(report['created_at']):%d %b, %H:%M} · report agent ({author})")


def detail(metric: str, values: dict[str, list[float]]) -> tuple[str, str]:
    """Second line of a measure's card and its colour."""
    low, high = min(values[metric]), max(values[metric])
    if metric == "aqi":
        return ui.band(ui.AQI_BANDS, values[metric][0])
    if metric == "uv_index":
        return ui.band(ui.UV_BANDS, values[metric][0])
    if metric == "rain_probability":
        rain = values.get("precip_mm", [])
        if high < DRY_BELOW and max(rain, default=0) < DRY_BELOW:
            return "No significant rain", "gray"  # same rule as the written report
        return f"up to {ui.format_value(metric, high)}, {sum(rain):.1f} mm", "gray"
    if metric == "wind_speed_ms" and "wind_dir_deg" in values:
        origin = ui.compass(values["wind_dir_deg"][0])
        return f"from {origin}, up to {ui.format_value(metric, high)}", "gray"
    return f"{ui.format_value(metric, low)} to {ui.format_value(metric, high)}", "gray"


def conditions(forecasts: pd.DataFrame) -> None:
    values = {
        metric: rows.sort_values("target_ts")["value"].tolist()
        for metric, rows in forecasts.groupby("metric")
    }
    with st.grid(3, min_column_width=230):
        for metric in (m for m in ui.ICONS if m in values):
            text, color = detail(metric, values)
            digits = 1 if metric == "rain_probability" else 2  # hides rain noise under 5%
            st.metric(
                ui.METRIC_NAMES[metric],
                ui.format_value(metric, values[metric][0]),
                text,
                delta_color=color,
                delta_arrow="off",
                icon=ui.ICONS[metric],
                chart_data=[round(v, digits) for v in values[metric]],
                chart_type="area",
                border=True,
                height="stretch",
            )


def trust(forecasts: pd.DataFrame) -> None:
    """Which measures to read with care, and which are missing from this run."""
    present = forecasts.drop_duplicates("metric").set_index("metric")["confidence"]
    names = {level: [ui.METRIC_NAMES[m] for m in present.index[present == level]]
             for level in ("low", "unknown")}
    if names["low"]:
        st.caption(
            f"{ui.confidence_badge('low')} {', '.join(names['low'])}. These forecasts were "
            "weak in testing, so treat them as a rough guide."
        )
    missing = [name for metric, name in ui.METRIC_NAMES.items() if metric not in present.index]
    if missing:
        st.warning(
            f"This run has no forecast for: {', '.join(missing)}. The other measures are "
            "complete.",
            icon=":material/warning:",
        )


def hourly(forecasts: pd.DataFrame) -> None:
    metrics = [m for m in ui.METRIC_NAMES if m in set(forecasts["metric"])]
    with ui.card("Hour by hour"):
        metric = st.pills(
            "Measure",
            metrics,
            default=metrics[0],
            required=True,
            format_func=ui.METRIC_NAMES.get,
            key="forecast_metric",
            label_visibility="collapsed",
        )
        rows = forecasts[forecasts["metric"] == metric].sort_values("target_ts")
        percent = metric == "rain_probability"
        scale = 100 if percent else 1
        peak = rows.loc[rows["value"].idxmax()]
        ui.line_chart(
            pd.DataFrame(
                {
                    "time": rows["local"].dt.strftime("%a %H:%M"),
                    "value": rows["value"] * scale,
                }
            ),
            "time",
            "value",
            f"{ui.METRIC_NAMES[metric]} by hour, highest at {peak['local']:%H:%M} "
            f"with {ui.format_value(metric, peak['value'])}",
            name=ui.METRIC_NAMES[metric],
            limits=ui.alert_limits(metric, scale),
            unit="%" if percent else ui.METRIC_UNITS[metric],
        )
        model = rows.iloc[0]["model"]
        error = rows["typical_error"].astype("float64").mean()
        usual = "" if pd.isna(error) else f" · usually within {ui.format_error(metric, error)}"
        st.caption(
            f"{ui.confidence_badge(rows.iloc[0]['confidence'])} "
            f"Model: {ui.MODEL_NAMES.get(model, model)}{usual}"
        )
        with st.expander("All measures as a table", icon=":material/table_rows:"):
            shown = [
                ui.format_value(m, v)
                for m, v in zip(forecasts["metric"], forecasts["value"], strict=True)
            ]
            table = forecasts.assign(shown=shown).pivot(
                index="local", columns="metric", values="shown"
            )[metrics]
            table.index = table.index.strftime("%a %d %b, %H:%M")
            st.dataframe(
                table.rename(columns=ui.METRIC_NAMES).rename_axis("Time").reset_index(),
                hide_index=True,
                placeholder="–",
                alt="Hourly forecast values for every measure",
            )


city = get_settings().city_name or "Your city"
rows = ui.load(data.load_forecasts, "The forecast")
if rows is not None and not rows:
    ui.header(city, "24-hour weather and air-quality forecast")
    ui.empty(
        "There is no recent forecast. Collect data and run the agents to create one.",
        "python -m agentweather.cli ingest\npython -m agentweather.cli agent-run",
    )
elif rows:
    frame = pd.DataFrame(rows)
    frame["target_ts"] = pd.to_datetime(frame["target_ts"], utc=True)
    frame["local"] = ui.local(frame["target_ts"])
    made = pd.Timestamp(frame["forecast_at"].max())
    this_hour = pd.Timestamp.now(tz="UTC").floor("h")
    ui.header(city, f"Next 24 hours · updated {ui.local(made):%d %b, %H:%M} ({ui.ago(made)})")
    if (this_hour - made) / HOUR > STALE_AFTER_HOURS:
        st.warning(
            f"This forecast was made {ui.ago(made)}. The hourly pipeline may have stopped.",
            icon=":material/history:",
        )
    upcoming = frame[frame["target_ts"] >= this_hour]
    frame = frame if upcoming.empty else upcoming
    conditions(frame)
    trust(frame)
    left, right = st.columns([3, 2])
    with left:
        report_card()
    with right:
        alerts_card()
    hourly(frame)

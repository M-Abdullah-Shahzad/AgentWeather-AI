"""Agent activity: active alerts per audience, alert history and LLM call health."""

import pandas as pd
import streamlit as st

from dashboard import data, ui

TIME = "%d %b %Y, %H:%M"


def active_card(alerts: list[dict]) -> None:
    with ui.card("Active alerts", "Hazards still present in the newest forecast."):
        if not alerts:
            st.markdown(":green-badge[:material/check_circle: No active alerts]")
            return
        audience = st.segmented_control(
            "Audience",
            list(ui.AUDIENCE_NAMES),
            default="public",
            required=True,
            format_func=lambda a: ui.AUDIENCE_NAMES[a].removeprefix("the ").capitalize(),
            key="alert_audience",
        )
        for row in (r for r in alerts if r["audience"] == audience):
            with st.container(border=True):
                st.markdown(
                    f"{ui.level_badge(row['level'])} "
                    f"**{ui.RULE_NAMES.get(row['rule_id'], row['rule_id'])}**  \n{row['message']}"
                )
                st.caption(f"Issued {ui.local(row['created_at']).strftime(TIME)}")


def history_card(alerts: list[dict]) -> None:
    with ui.card("Alert history"):
        if not alerts:
            st.caption("No alerts have been issued yet.")
            return
        frame = pd.DataFrame(alerts)
        audiences = {k: v.removeprefix("the ").capitalize() for k, v in ui.AUDIENCE_NAMES.items()}
        st.dataframe(
            pd.DataFrame(
                {
                    "Issued": ui.local(frame["created_at"]).dt.strftime(TIME),
                    "Hazard": frame["rule_id"].map(ui.RULE_NAMES).fillna(frame["rule_id"]),
                    "Level": frame["level"].str.capitalize(),
                    "Audience": frame["audience"].map(audiences),
                    "Message": frame["message"],
                }
            ),
            hide_index=True,
            placeholder="–",
            alt="All alerts issued, newest first",
        )


def calls_card(calls: list[dict], failures: list[dict]) -> None:
    with ui.card(
        "AI calls",
        "Every language-model attempt. A failed attempt falls back to the backup model, then "
        "to a standard template. Only Groq's free plan is used.",
    ):
        if not calls:
            st.caption("No language-model calls have been recorded yet.")
            return
        frame = pd.DataFrame(calls)
        if st.toggle("Failed only", key="failed_only"):
            frame = frame[frame["status"] != "ok"]
        if frame.empty:
            st.caption("No failed calls.")
            return
        errors = {row["call_id"]: row["error_type"] for row in failures}
        st.dataframe(
            pd.DataFrame(
                {
                    "Time": ui.local(frame["called_at"]).dt.strftime(TIME),
                    "Agent": frame["agent"].map(ui.AGENT_NAMES).fillna(frame["agent"]),
                    "Model": frame["model"],
                    "Result": frame["status"].map({"ok": "Succeeded", "error": "Failed"}),
                    "Error": frame["call_id"].map(errors).fillna(""),
                    "Latency": frame["latency_ms"],
                    "Tokens": frame["prompt_tokens"] + frame["completion_tokens"],
                    "Calls left today": frame["requests_left"].where(frame["requests_left"] >= 0),
                }
            ),
            column_config={"Latency": st.column_config.NumberColumn(format="%.0f ms")},
            hide_index=True,
            placeholder="–",
            alt="Language-model calls with result and latency",
        )


ui.header("Alerts and agents", "What the agents warned about and how their AI calls went.")
active = ui.load(data.load_active_alerts, "Active alerts")
issued = ui.load(data.load_alerts, "Alert history")
calls = ui.load(data.load_agent_calls, "The call log")
failures = ui.load(data.load_agent_failures, "The failure log")
if all(rows is not None for rows in (active, issued, calls, failures)):
    ok = [row["latency_ms"] for row in calls if row["status"] == "ok"]
    with st.grid(5, min_column_width=160):
        st.metric("Active hazards", len({row["rule_id"] for row in active}), border=True)
        st.metric("Alerts issued", len(issued), border=True)
        st.metric(
            "AI success rate",
            f"{100 * len(ok) / len(calls):.0f}%" if calls else "No calls",
            border=True,
            help=f"{len(ok)} of {len(calls)} recorded attempts.",
        )
        st.metric(
            "Typical AI response",
            f"{pd.Series(ok).median() / 1000:.1f} s" if ok else "No data",
            border=True,
            help="Median time of successful calls.",
        )
        day_ago = pd.Timestamp.now(tz="UTC") - pd.Timedelta(1, unit="D")
        st.metric(
            "AI tokens, last 24 h",
            f"""{sum(
                row["prompt_tokens"] + row["completion_tokens"]
                for row in calls
                if pd.Timestamp(row["called_at"]) > day_ago
            ):,}""",
            border=True,
            help="Prompt and reply tokens of the recorded calls.",
        )
    active_card(active)
    history_card(issued)
    calls_card(calls, failures)

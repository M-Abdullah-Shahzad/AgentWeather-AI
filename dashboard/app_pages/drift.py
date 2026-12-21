"""Data and model drift events and what the drift agent did about them."""

import pandas as pd
import streamlit as st

from dashboard import data, ui

ACTIONS = {
    "logged": "Recorded",
    "retraining_requested": "Retraining requested",
    "retraining_already_requested": "Retraining already requested",
    "retraining_cooldown": "Waiting for recent retraining",
    "dispatch_failed": "Retraining request failed",
}
KINDS = {"data": "Data", "model": "Model"}
COLUMNS = ["observed_at", "metric", "drift_type", "score", "threshold", "action_taken"]


def summary(events: pd.DataFrame) -> None:
    since = pd.Timestamp.now(tz="UTC") - pd.Timedelta(7, unit="D")
    week = events[events["observed_at"] > since]
    requested = events[events["action_taken"] == "retraining_requested"]["observed_at"]
    with st.grid(3, min_column_width=200):
        for kind, label in KINDS.items():
            count = week[week["drift_type"] == kind]["metric"].nunique()
            st.metric(
                f"{label} drift, last 7 days",
                f"{count} signal{'' if count == 1 else 's'}",
                border=True,
            )
        st.metric(
            "Last retraining request",
            f"{ui.local(requested.max()):%d %b %Y}" if len(requested) else "None",
            border=True,
        )


def latest_card(events: pd.DataFrame) -> None:
    newest = events[events["observed_at"] == events["observed_at"].max()]
    newest = newest.assign(
        ratio=newest["score"] / newest["threshold"],
        name=newest["metric"].map(ui.feature_label)
        + " ("
        + newest["drift_type"].map(KINDS).str.lower()
        + ")",
    )
    newest = newest.sort_values("ratio", ascending=False).head(12)
    with ui.card(
        "Latest drift",
        f"{ui.local(newest['observed_at'].iloc[0]):%d %b %Y, %H:%M}. Score divided by its "
        "threshold, so 1 is the limit.",
    ):
        ui.bar_chart(
            newest,
            "name",
            "ratio",
            "Latest drift scores relative to their limits",
            name="Score / threshold",
            horizontal=True,
            number_format="%.1f",
            reference=(1, "Limit"),
        )


def events_card(events: pd.DataFrame) -> None:
    actions = events["action_taken"]
    with ui.card("All events"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Time": ui.local(events["observed_at"]).dt.strftime("%d %b %Y, %H:%M"),
                    "Signal": events["metric"].map(ui.feature_label),
                    "Type": events["drift_type"].map(KINDS),
                    "Score": events["score"],
                    "Threshold": events["threshold"],
                    "Action": actions.map(ACTIONS).fillna(actions),
                }
            ),
            column_config={
                column: st.column_config.NumberColumn(format="%.2f")
                for column in ("Score", "Threshold")
            },
            hide_index=True,
            placeholder="–",
            alt="Drift events with score, threshold and action",
        )


def retraining_banner(events: pd.DataFrame) -> None:
    requested = events[events["action_taken"] == "retraining_requested"]
    if requested.empty:
        return
    newest = requested["observed_at"].max()
    if pd.Timestamp.now(tz="UTC") - newest > pd.Timedelta(2, unit="D"):
        return
    signals = requested[requested["observed_at"] == newest]["metric"].map(ui.feature_label)
    st.info(
        f"Retraining was requested {ui.ago(newest)} because of {', '.join(sorted(signals))}. "
        "New models replace the current ones only if they score better.",
        icon=":material/model_training:",
    )


def quality_card(quality: dict) -> None:
    station = quality["station"]
    with ui.card("Input data", "Checks on the last 24 hours of observations."):
        if quality["healthy"]:
            st.markdown(":green-badge[:material/check_circle: All checks passed]")
        else:
            problems = []
            if quality["stale"]:
                age = quality["staleness_hours"]
                problems.append(
                    "no recent observations" if age is None else f"newest hour is {age:.0f} h old"
                )
            if quality["duplicate_hours"]:
                problems.append(f"{quality['duplicate_hours']} repeated hours")
            problems += [
                f"{ui.feature_label(name)} outside its possible range"
                for name in quality["out_of_range"]
            ]
            problems += [
                f"{ui.feature_label(name)} missing for {share:.0%} of hours"
                for name, share in quality["missing_fraction"].items()
                if share > 0.2 and name != "aqi_aqicn"
            ]
            st.markdown(f":orange-badge[:material/warning: Needs attention] {'; '.join(problems)}")
        if station["hours_compared"]:
            st.caption(
                f"The calculated air quality index differs from the city's AQICN station by "
                f"{station['mean_absolute_difference']:.0f} points on average "
                f"({station['hours_compared']} hours compared in the last 7 days)."
            )
        else:
            st.caption("No AQICN station reading in the last 7 days to compare with.")
        for note in quality["notes"]:
            st.caption(f":material/info: {note[:1].upper()}{note[1:]}")


ui.header("Drift", "Whether the weather or the models have moved away from what was learned.")
rows = ui.load(data.load_drift_events, "Drift events")
if rows is not None:
    events = pd.DataFrame(rows, columns=COLUMNS)
    events["observed_at"] = pd.to_datetime(events["observed_at"], utc=True)
    retraining_banner(events)
    summary(events)
    quality = ui.load(data.load_quality, "Data quality")
    if quality is not None:
        quality_card(quality)
    if events.empty:
        with st.container(border=True):
            st.markdown(":green-badge[:material/check_circle: No drift recorded]")
            st.caption("Live data and forecast errors look like those seen in training.")
    else:
        latest_card(events)
        events_card(events)
    with st.expander("How drift is measured", icon=":material/help:"):
        st.markdown(
            "**Data drift** compares the last 7 days with the same season in the training data. "
            "It looks at the weekly average, without the usual daily cycle and the season's "
            "trend, and at how much the values vary, which exposes a stuck sensor. The score "
            "counts standard deviations from an ordinary week. "
            "Retraining is requested when several signals drift together.\n\n"
            "**Model drift** compares the error of last week's forecasts with the error measured "
            "in validation. One drifting model is enough to request retraining.\n\n"
            "Retraining is requested at most once per cooldown period (a day by default), and a "
            "GitHub issue tells the team."
        )

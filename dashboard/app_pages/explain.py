"""SHAP: which inputs pushed a forecast up or down."""

import numpy as np
import pandas as pd
import streamlit as st

from dashboard import data, ui

TOP = 12


def effects(item: dict) -> pd.DataFrame | None:
    """Signed effect per input, strongest first; None when the artifact is inconsistent."""
    values = np.asarray(item["shap_values"], dtype=float)
    values = values.reshape(-1, values.shape[-1]).mean(axis=0)
    if len(values) != len(item["feature_names"]):
        return None
    if item["target"] == "rain_probability":
        values = values * 100
    frame = pd.DataFrame(
        {"input": [ui.feature_label(name) for name in item["feature_names"]], "effect": values}
    )
    return frame.reindex(frame["effect"].abs().sort_values(ascending=False).index)


def unit(target: str) -> str:
    if target == "rain_probability":
        return "percentage points"
    if target == "wind_dir_deg":
        return "east-west direction component"
    return ui.METRIC_UNITS[target]


ui.header("Why this forecast", "The inputs that moved the 24-hour-ahead forecast most (SHAP).")
explanations = ui.load(data.load_explanations, "Explanations")
if explanations is not None and not explanations:
    ui.empty(
        "There are no explanations yet. A training run creates them.",
        "python -m agentweather.cli train",
    )
elif explanations:
    by_target = {item["target"]: item for item in explanations}
    target = st.selectbox(
        "Forecast",
        [metric for metric in ui.METRIC_NAMES if metric in by_target],
        format_func=ui.METRIC_NAMES.get,
        key="shap_target",
        width=300,
    )
    item = by_target[target]
    frame = effects(item)
    if frame is None:
        st.error("This explanation does not match its feature list. Run training again.")
    else:
        compared_with = (
            "the usual chance of rain"
            if item.get("output_semantics") == "probability"
            else "the same hour yesterday"
        )
        with ui.card(
            "Strongest influences",
            f"Bars to the right raised the forecast compared with {compared_with}; bars to the "
            f"left lowered it. Unit: {unit(target)}.",
        ):
            ui.bar_chart(
                frame.head(TOP),
                "input",
                "effect",
                f"Inputs with the largest effect on {ui.METRIC_NAMES[target]}",
                name="Effect",
                horizontal=True,
            )
            made = (
                f" · forecast made from {ui.local(item['origin']):%d %b %Y, %H:%M}"
                if item.get("origin")
                else ""
            )
            st.caption(f"Model: {ui.MODEL_NAMES.get(item['model'], item['model'])}{made}")
            if item.get("now_share", 0) >= 0.01:
                st.caption(
                    f"The bars explain the model's part of the forecast. "
                    f"{item['now_share']:.0%} of it is simply the current value."
                )
        with st.expander("All inputs", icon=":material/table_rows:"):
            st.dataframe(
                frame.rename(columns={"input": "Input", "effect": "Effect"}),
                column_config={"Effect": st.column_config.NumberColumn(format="%.3f")},
                hide_index=True,
                placeholder="–",
                alt="Effect of every input on the forecast",
            )

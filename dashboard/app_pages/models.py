"""Model comparison per forecast target and across training runs."""

import pandas as pd
import streamlit as st

from dashboard import data, ui


def summary(latest: pd.DataFrame, chosen: pd.DataFrame) -> None:
    with st.grid(3, min_column_width=200):
        trained = ui.local(latest["trained_at"].max())
        st.metric("Last training", f"{trained:%d %b %Y}", border=True)
        st.metric(
            "Ready for production",
            f"{int(chosen['production_ready'].sum())} of {len(chosen)}",
            border=True,
            help="The selected model is not a baseline, beats persistence in validation and "
            "is at least as good as the best baseline on the test period.",
        )
        st.metric(
            "Typical improvement",
            f"{chosen['improvement'].median():.0f}%",
            border=True,
            help="Median error reduction compared with persistence (assuming no change).",
        )


def selected_card(chosen: pd.DataFrame) -> None:
    order = {metric: i for i, metric in enumerate(ui.METRIC_NAMES)}
    chosen = chosen.sort_values("target", key=lambda column: column.map(order))
    with ui.card(
        "Selected models", "Improvement is the error reduction compared with assuming no change."
    ):
        st.dataframe(
            pd.DataFrame(
                {
                    "Forecast": chosen["target"].map(ui.METRIC_NAMES),
                    "Model": chosen["model"].map(ui.MODEL_NAMES).fillna(chosen["model"]),
                    "Improvement": chosen["improvement"],
                    "Error measure": chosen["primary_metric"].map(ui.ERROR_NAMES),
                    "Error": chosen["test_score"],
                    "MAE": chosen["mae"],
                    "R²": chosen["r2"],
                    "Ready": chosen["production_ready"],
                }
            ),
            column_config={
                "Improvement": st.column_config.NumberColumn(format="%.0f%%"),
                **{
                    column: st.column_config.NumberColumn(format="%.2f")
                    for column in ("Error", "MAE", "R²")
                },
            },
            hide_index=True,
            placeholder="–",
            alt="Selected model and test scores for each forecast",
        )


def comparison_card(rows: pd.DataFrame, target: str) -> None:
    rows = rows.dropna(subset=["test_score"]).sort_values("test_score")
    if rows.empty:
        return
    names = rows["model"].map(ui.MODEL_NAMES).fillna(rows["model"])
    names = names.where(~rows["selected"], names + " (selected)")
    measure = ui.ERROR_NAMES.get(rows["primary_metric"].iloc[0], "Error")
    with ui.card(
        f"{measure} on the test period",
        "Lower is better. Models are selected on validation data, so the selected one is not "
        "always the best here.",
    ):
        ui.bar_chart(
            rows.assign(name=names),
            "name",
            "test_score",
            f"Test error of each model for {ui.METRIC_NAMES[target]}",
            name=measure,
            horizontal=True,
            number_format="%.3f",
        )


def runs_card(runs: pd.DataFrame, target: str) -> None:
    runs = runs.dropna(subset=["improvement"]).sort_values("run_id")
    if len(runs) < 2:
        return
    with ui.card("Improvement across training runs"):
        ui.line_chart(
            runs.assign(day=ui.local(runs["trained_at"]).dt.strftime("%d %b, %H:%M")),
            "day",
            "improvement",
            f"Improvement over persistence for {ui.METRIC_NAMES[target]} per training run",
            name="Improvement",
            number_format="%.0f",
            unit="%",
        )


ui.header("Model quality", "Every candidate model is tested on recent weeks it never saw.")
rows = ui.load(data.load_evaluations, "Training results")
if rows is not None and not rows:
    ui.empty("There are no training results yet.", "python -m agentweather.cli train")
elif rows:
    results = pd.DataFrame(rows)
    for column in ("test_score", "test_skill", "mae", "r2"):
        results[column] = pd.to_numeric(results[column], errors="coerce")
    for column in ("selected", "production_ready"):
        results[column] = results[column].astype(bool)
    results["trained_at"] = pd.to_datetime(results["trained_at"], utc=True)
    results["improvement"] = 100 * results["test_skill"]
    # Each target's own newest run: a run can retrain only some of them
    latest = results[results["run_id"] == results.groupby("target")["run_id"].transform("max")]
    chosen = latest[latest["selected"]]
    summary(latest, chosen)
    selected_card(chosen)
    target = st.selectbox(
        "Compare models for",
        [metric for metric in ui.METRIC_NAMES if metric in set(latest["target"])],
        format_func=ui.METRIC_NAMES.get,
        key="model_target",
        width=300,
    )
    comparison_card(latest[latest["target"] == target], target)
    runs_card(results[(results["target"] == target) & results["selected"]], target)

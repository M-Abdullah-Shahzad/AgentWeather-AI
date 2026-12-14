"""AgentWeather Streamlit dashboard entry point."""

import streamlit as st

from dashboard.views import (
    render_agent_activity,
    render_assistant,
    render_eda,
    render_explainability,
    render_forecast,
    render_monitoring,
)

st.set_page_config(
    page_title="AgentWeather",
    page_icon="🌦️",
    layout="wide",
)

st.title("AgentWeather", anchor=False)
st.caption("24-hour weather and air-quality intelligence")

page = st.segmented_control(
    "Dashboard section",
    [
        "Forecast",
        "Agent activity",
        "EDA",
        "Explainability",
        "Monitoring",
        "Assistant",
    ],
    default="Forecast",
    key="dashboard_page",
)

renderers = {
    "Forecast": render_forecast,
    "Agent activity": render_agent_activity,
    "EDA": render_eda,
    "Explainability": render_explainability,
    "Monitoring": render_monitoring,
    "Assistant": render_assistant,
}
renderers[page or "Forecast"]()

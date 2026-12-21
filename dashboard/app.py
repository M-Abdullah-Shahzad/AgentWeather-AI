"""AgentWeather dashboard entry point: page frame and navigation."""

import sys
from pathlib import Path

import streamlit as st

# Hosts such as Streamlit Community Cloud run this file without installing the project
ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dashboard import ui  # noqa: E402

st.set_page_config(
    page_title="AgentWeather",
    page_icon=":material/partly_cloudy_day:",
    layout="wide",
)

PAGES = {
    "Weather": [
        ("forecast", "Forecast", "thermostat"),
        ("alerts", "Alerts and agents", "notifications_active"),
        ("assistant", "Assistant", "forum"),
    ],
    "Analysis": [
        ("history", "History", "query_stats"),
        ("explain", "Why this forecast", "account_tree"),
    ],
    "Operations": [
        ("models", "Model quality", "leaderboard"),
        ("drift", "Drift", "monitor_heart"),
    ],
}

page = st.navigation(
    {
        section: [
            st.Page(
                f"app_pages/{name}.py",
                title=title,
                icon=f":material/{icon}:",
                default=name == "forecast",
            )
            for name, title, icon in pages
        ]
        for section, pages in PAGES.items()
    }
)
ui.sidebar()
page.run()

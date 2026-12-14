"""Chat grounded in the stored forecast, alerts and report."""

import streamlit as st

from dashboard import assistant, data, ui

SUGGESTIONS = [
    "When is the air cleanest?",
    "Will it rain in the next 24 hours?",
    "When will it be warmest?",
]

ui.header("Assistant", "Answers come only from the latest forecast, alerts and report.")
chat = st.session_state.setdefault("weather_chat", [])
for message in chat:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about the next 24 hours", max_chars=1000)
if not chat and not question:
    question = st.pills("Try asking", SUGGESTIONS, key="suggestion")
if question:
    forecasts = ui.load(data.load_forecasts, "The forecast")
    alerts = ui.load(data.load_active_alerts, "Alerts")
    report = ui.load(data.load_latest_report, "The weather report")
    if forecasts is not None and alerts is not None:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"), st.spinner("Checking the forecast"):
            answer = assistant.answer_weather_question(question, forecasts, alerts, report)
            st.markdown(answer)
        chat += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]

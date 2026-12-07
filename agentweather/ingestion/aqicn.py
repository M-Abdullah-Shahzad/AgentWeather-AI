"""AQICN (World Air Quality Index) station feed client."""

import pandas as pd

from agentweather.features.schema import TS
from agentweather.ingestion.http import ApiError, get_json

BASE = "https://api.waqi.info"


def parse_feed(payload: dict) -> pd.DataFrame:
    if payload.get("status") != "ok":
        raise ApiError(f"AQICN error: {payload.get('data')}")
    data = payload["data"]
    aqi = data.get("aqi")
    # AQICN reports "-" when the station has no current reading
    aqi = float(aqi) if isinstance(aqi, int | float) else None
    ts = pd.Timestamp(data["time"]["v"], unit="s", tz="UTC").floor("h")
    return pd.DataFrame([{TS: ts, "aqi_aqicn": aqi}])


def fetch_feed(lat: float, lon: float, token: str) -> pd.DataFrame:
    payload = get_json(f"{BASE}/feed/geo:{lat};{lon}/", {"token": token})
    return parse_feed(payload)

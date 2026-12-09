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
    return pd.DataFrame([{TS: parse_time(data["time"]), "aqi_aqicn": aqi}])


def parse_time(t: dict) -> pd.Timestamp:
    """Station time → UTC hour.

    AQICN's `time.v` is the station's *local* wall-clock time written as an
    epoch, not a real UTC epoch, so it must not be read as UTC. `time.iso`
    carries the offset explicitly; `v` minus `tz` is the fallback.
    """
    if t.get("iso"):
        return pd.Timestamp(t["iso"]).tz_convert("UTC").floor("h")
    sign = -1 if t["tz"].startswith("-") else 1
    hh, mm = t["tz"].lstrip("+-").split(":")
    offset = pd.Timedelta(int(hh) * 60 + int(mm), unit="min") * sign
    return (pd.Timestamp(t["v"], unit="s", tz="UTC") - offset).floor("h")


def fetch_feed(lat: float, lon: float, token: str) -> pd.DataFrame:
    payload = get_json(f"{BASE}/feed/geo:{lat};{lon}/", {"token": token})
    return parse_feed(payload)

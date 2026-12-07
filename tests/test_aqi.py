import pytest

from agentweather.features.aqi import compute_aqi, sub_indices


@pytest.mark.parametrize(
    ("pm25", "expected"),
    [(0.0, 0), (9.0, 50), (9.1, 51), (35.4, 100), (55.4, 150), (125.4, 200), (325.4, 500)],
)
def test_pm25_breakpoints(pm25, expected):
    assert compute_aqi(pm2_5=pm25) == expected


def test_overall_is_max_of_sub_indices():
    subs = sub_indices(pm2_5=40.0, pm10=20.0)
    assert compute_aqi(pm2_5=40.0, pm10=20.0) == round(max(v for v in subs.values() if v))


def test_gas_conversion_no2():
    # 100 ppb NO2 ≈ 188.2 µg/m³ → top of the "Moderate" band (AQI 100)
    assert compute_aqi(no2=188.2) == 100


def test_missing_everything_returns_none():
    assert compute_aqi() is None
    assert compute_aqi(pm2_5=float("nan")) is None


def test_beyond_scale_caps_at_500():
    assert compute_aqi(pm2_5=900.0) == 500

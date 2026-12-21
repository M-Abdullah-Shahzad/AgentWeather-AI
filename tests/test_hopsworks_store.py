"""HopsworksStore against a fake `hopsworks` client (no network, no hopsworks install)."""

import sys
import types

import pandas as pd
import pytest

from agentweather.config import Settings
from agentweather.feature_store.schemas import (
    FEATURE_GROUPS,
    RAW_OBSERVATIONS,
    WEATHER_FEATURES,
    WEATHER_FV,
    WEATHER_TARGETS,
)
from agentweather.feature_store.store import HopsworksStore, StoreReadError, StoreWriteError
from agentweather.features.schema import TS
from agentweather.pipelines import core
from tests.pipeline_fakes import H0, collection


class Cond:
    def __init__(self, text):
        self.text = text

    def __and__(self, other):
        return Cond(f"({self.text} & {other.text})")


class Feature:
    def __init__(self, name):
        self.name = name

    def __ge__(self, v):
        return Cond(f"{self.name}>={v.isoformat()}")

    def __le__(self, v):
        return Cond(f"{self.name}<={v.isoformat()}")


class Query:
    def __init__(self, fg, cols=None, cond=None):
        self.fg, self.cols, self.cond, self.joined = fg, cols, cond, None

    def filter(self, cond):
        self.fg.filters.append(cond.text)
        return Query(self.fg, self.cols, cond)

    def join(self, other, on, join_type):
        self.joined = (other, on, join_type)
        return self

    def read(self, dataframe_type):
        assert dataframe_type == "pandas"
        self.fg.reads += 1
        if self.fg.read_errors:
            raise self.fg.read_errors.pop(0)
        return self.fg.data


class FakeFG:
    def __init__(self, name, data=None):
        self.name, self.data = name, data
        self.inserts, self.filters, self.deleted = [], [], False
        self.reads, self.read_errors, self.write_errors = 0, [], []

    def insert(self, df, write_options):
        if self.write_errors:
            raise self.write_errors.pop(0)
        self.inserts.append((df, write_options))

    def get_feature(self, name):
        return Feature(name)

    def select_all(self):
        return Query(self)

    def select(self, cols):
        return Query(self, cols)

    def delete(self):
        self.deleted = True


class FakeFS:
    name = "agentweather_featurestore"

    def __init__(self, existing=None):
        self.groups = dict(existing or {})
        self.created, self.views = [], []
        self.lookup_error = None

    def get_feature_group(self, name, version):
        # hsfs 5.2.5: None when the group does not exist; other failures raise
        if self.lookup_error is not None:
            raise self.lookup_error
        return self.groups.get(name)

    def get_or_create_feature_group(self, **kw):
        self.created.append(kw)
        self.groups[kw["name"]] = FakeFG(kw["name"])
        return self.groups[kw["name"]]

    def get_or_create_feature_view(self, **kw):
        self.views.append(kw)

    def get_feature_view(self, name, version):
        raise RuntimeError("not found")


@pytest.fixture
def fake_hopsworks(monkeypatch):
    fs = FakeFS()
    logins = []

    class Project:
        name = "agentweather"

        def get_feature_store(self):
            return fs

    def login(**kw):
        logins.append(kw)
        return Project()

    hosts = types.SimpleNamespace(SAAS_HOST="serverless.example.org")
    module = types.SimpleNamespace(login=login, constants=types.SimpleNamespace(HOSTS=hosts))
    monkeypatch.setitem(sys.modules, "hopsworks", module)
    return fs, logins


def _settings(**kw):
    base = {"hopsworks_api_key": "HW-SECRET", "hopsworks_project": "agentweather"}
    return Settings(_env_file=None, **{**base, **kw})


def test_login_always_names_the_host(fake_hopsworks, monkeypatch):
    # GitHub Actions and Docker Compose pass an unset variable as an empty string. The
    # client would read it from the environment and fail, so the host is always explicit.
    monkeypatch.setenv("HOPSWORKS_HOST", "")
    fs, logins = fake_hopsworks
    HopsworksStore(_settings()).connect()
    HopsworksStore(_settings(hopsworks_host="hw.example.org")).connect()
    assert logins[0] == {
        "project": "agentweather",
        "api_key_value": "HW-SECRET",
        "host": "serverless.example.org",
    }
    assert logins[1]["host"] == "hw.example.org"


def test_missing_credentials_fail_without_echoing_them(fake_hopsworks):
    with pytest.raises(RuntimeError, match="HOPSWORKS_API_KEY and HOPSWORKS_PROJECT") as err:
        HopsworksStore(_settings(hopsworks_project="")).connect()
    assert "HW-SECRET" not in str(err.value)


def test_insert_creates_group_and_upserts_validated_rows(fake_hopsworks):
    fs, _ = fake_hopsworks
    raw, _ = core.raw_rows(collection([H0]), "r1", H0)
    assert HopsworksStore(_settings()).insert(RAW_OBSERVATIONS, raw) == 3
    created = fs.created[0]
    assert created["name"] == "raw_observations" and created["version"] == 1
    assert created["primary_key"] == ["source", TS] and created["event_time"] == TS
    assert created["statistics_config"] is False and created["online_enabled"] is False
    df, options = fs.groups["raw_observations"].inserts[0]
    assert options == {"wait_for_job": False}
    assert list(df.columns) == RAW_OBSERVATIONS.column_names


def test_read_filters_by_event_time_and_returns_utc(fake_hopsworks):
    fs, _ = fake_hopsworks
    raw, _ = core.raw_rows(collection([H0]), "r1", H0)
    stored = raw.assign(**{TS: raw[TS].dt.tz_localize(None)})  # Hopsworks returns naive UTC
    fs.groups["raw_observations"] = FakeFG("raw_observations", stored)
    out = HopsworksStore(_settings()).read(RAW_OBSERVATIONS, H0, H0)
    assert fs.groups["raw_observations"].filters == [
        "(ts>=2026-03-10T12:00:00 & ts<=2026-03-10T12:00:00)"
    ]
    assert str(out[TS].dt.tz) == "UTC" and len(out) == 3


def test_read_of_missing_group_is_empty(fake_hopsworks):
    out = HopsworksStore(_settings()).read(WEATHER_FEATURES)
    assert out.empty and list(out.columns) == WEATHER_FEATURES.column_names


def test_read_retries_then_succeeds(fake_hopsworks):
    fs, _ = fake_hopsworks
    fg = fs.groups["raw_observations"] = FakeFG("raw_observations", None)
    fg.read_errors = [ConnectionError("blip")]
    waits = []
    out = HopsworksStore(_settings(), sleep=waits.append).read(RAW_OBSERVATIONS)
    assert out.empty and fg.reads == 2 and waits == [2.0]


def test_failed_read_raises_instead_of_reading_as_empty(fake_hopsworks):
    # An empty frame would look like "no data": the hourly run could then mark hours
    # missing or rewrite served rows. A read that keeps failing must abort the run.
    fs, _ = fake_hopsworks
    fg = fs.groups["raw_observations"] = FakeFG("raw_observations", None)
    fg.read_errors = [ConnectionError("token=HW-SECRET")] * 3
    waits = []
    with pytest.raises(StoreReadError, match="after 3 attempts: ConnectionError") as err:
        HopsworksStore(_settings(), sleep=waits.append).read(RAW_OBSERVATIONS)
    assert "HW-SECRET" not in str(err.value)
    assert fg.reads == 3 and waits == [2.0, 4.0]


def test_failed_write_is_retried(fake_hopsworks):
    # Seen live on 21 Dec: a passing storage error ended an agent run. Rows are upserted
    # on the primary key, so writing them again cannot duplicate them.
    fs, _ = fake_hopsworks
    fg = fs.groups["raw_observations"] = FakeFG("raw_observations", None)
    fg.write_errors = [OSError("Generic HdfsObjectStore error")]
    waits = []
    rows, _ = core.raw_rows(collection([H0]), "r1", H0)
    n = HopsworksStore(_settings(), sleep=waits.append).insert(RAW_OBSERVATIONS, rows)
    assert n == len(rows) and len(fg.inserts) == 1 and waits == [2.0]


def test_write_that_keeps_failing_raises_without_the_message(fake_hopsworks):
    fs, _ = fake_hopsworks
    fg = fs.groups["raw_observations"] = FakeFG("raw_observations", None)
    fg.write_errors = [OSError("token=HW-SECRET")] * 3
    waits = []
    with pytest.raises(StoreWriteError, match="after 3 attempts: OSError") as err:
        HopsworksStore(_settings(), sleep=waits.append).insert(
            RAW_OBSERVATIONS, core.raw_rows(collection([H0]), "r1", H0)[0]
        )
    assert "HW-SECRET" not in str(err.value)
    assert not fg.inserts and waits == [2.0, 4.0]


def test_group_lookup_errors_propagate(fake_hopsworks):
    fs, _ = fake_hopsworks
    fs.lookup_error = PermissionError("403")
    with pytest.raises(PermissionError):
        HopsworksStore(_settings()).read(RAW_OBSERVATIONS)


def test_feature_view_deferred_until_both_groups_exist(fake_hopsworks):
    # get_or_create_feature_group returns an unsaved group; a view must not be built
    # on it. The first run that has written both groups creates the view.
    fs, _ = fake_hopsworks
    store = HopsworksStore(_settings())
    store.ensure_feature_view(WEATHER_FV)
    fs.groups[WEATHER_FEATURES.name] = FakeFG(WEATHER_FEATURES.name)
    store.ensure_feature_view(WEATHER_FV)
    assert fs.views == []
    fs.groups[WEATHER_TARGETS.name] = FakeFG(WEATHER_TARGETS.name)
    store.ensure_feature_view(WEATHER_FV)
    assert len(fs.views) == 1


def test_feature_view_joins_labels_with_helper_columns(fake_hopsworks):
    fs, _ = fake_hopsworks
    for spec in (WEATHER_FEATURES, WEATHER_TARGETS):
        fs.groups[spec.name] = FakeFG(spec.name)
    HopsworksStore(_settings()).ensure_feature_view(WEATHER_FV)
    view = fs.views[0]
    assert view["name"] == "weather_fv" and view["version"] == 1
    assert view["labels"] == list(WEATHER_FV.labels)
    assert view["training_helper_columns"] == list(WEATHER_FV.helper_columns)
    query = view["query"]
    assert query.cols[: 1 + len(WEATHER_FV.features)] == [TS, *WEATHER_FV.features]
    other, on, how = query.joined
    assert other.fg.name == WEATHER_TARGETS.name and on == [TS] and how == "left"


def test_check_is_read_only(fake_hopsworks):
    fs, _ = fake_hopsworks
    report = HopsworksStore(_settings()).check()
    assert report["project"] == "agentweather"
    assert report["raw_observations_v1"] == "not created"
    assert report["weather_fv_v1"] == "not created"
    assert fs.created == [] and fs.views == []


def test_delete_only_allowed_for_suffixed_test_groups(fake_hopsworks):
    fs, _ = fake_hopsworks
    with pytest.raises(RuntimeError, match="refusing"):
        HopsworksStore(_settings()).delete_groups()
    for spec in FEATURE_GROUPS:
        fs.groups[f"{spec.name}_test"] = FakeFG(f"{spec.name}_test")
    HopsworksStore(_settings(), suffix="_test").delete_groups()
    assert all(fs.groups[f"{s.name}_test"].deleted for s in FEATURE_GROUPS)


def test_empty_insert_does_not_create_a_group(fake_hopsworks):
    fs, _ = fake_hopsworks
    empty = pd.DataFrame(columns=RAW_OBSERVATIONS.column_names)
    assert HopsworksStore(_settings()).insert(RAW_OBSERVATIONS, empty) == 0
    assert fs.created == []


def test_read_without_credentials_raises_instead_of_returning_nothing(fake_hopsworks):
    with pytest.raises(RuntimeError, match="must be set"):
        HopsworksStore(_settings(hopsworks_api_key="")).read(RAW_OBSERVATIONS)


class FakeView:
    deleted = False

    def delete(self):
        self.deleted = True


def test_a_test_store_never_touches_the_production_feature_view(fake_hopsworks):
    fs, _ = fake_hopsworks
    views = {"weather_fv": FakeView(), "weather_fv_test": FakeView()}
    fs.get_feature_view = lambda name, version: views.get(name)
    for spec in (WEATHER_FEATURES, WEATHER_TARGETS):
        fs.groups[f"{spec.name}_test"] = FakeFG(f"{spec.name}_test")
    store = HopsworksStore(_settings(), suffix="_test")
    store.ensure_feature_view(WEATHER_FV)
    assert fs.views[0]["name"] == "weather_fv_test"
    assert store.check()["weather_fv_test_v1"] == "exists"
    store.delete_groups()
    assert views["weather_fv_test"].deleted and not views["weather_fv"].deleted

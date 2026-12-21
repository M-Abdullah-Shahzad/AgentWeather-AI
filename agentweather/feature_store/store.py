"""Feature Store access: Hopsworks in production, an in-memory store in tests.

Both implement the same small interface. Writes are validated against the spec
and are upserts on the primary key, so re-running an hour or a backfill range
never creates duplicate rows.

`hopsworks` is imported lazily: CI and unit tests run without it installed.
"""

import logging
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any, Protocol

import pandas as pd

from agentweather.config import Settings
from agentweather.feature_store.schemas import (
    FEATURE_GROUPS,
    WEATHER_FEATURES,
    WEATHER_FV,
    WEATHER_TARGETS,
    FeatureGroupSpec,
    FeatureViewSpec,
    validate,
)
from agentweather.features.schema import TS
from agentweather.hopsworks_login import login

log = logging.getLogger(__name__)


class StoreReadError(RuntimeError):
    """The Feature Store could not be read. Runs abort instead of guessing."""


class StoreWriteError(RuntimeError):
    """A write to the Feature Store failed on every attempt."""


class FeatureStore(Protocol):
    def insert(self, spec: FeatureGroupSpec, df: pd.DataFrame) -> int: ...

    def read(
        self,
        spec: FeatureGroupSpec,
        start: pd.Timestamp | None = None,
        end: pd.Timestamp | None = None,
    ) -> pd.DataFrame: ...

    def ensure_feature_view(self, fv: FeatureViewSpec) -> None: ...


def empty_frame(spec: FeatureGroupSpec) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in spec.column_names})


def conform(df: pd.DataFrame, spec: FeatureGroupSpec) -> pd.DataFrame:
    """Bring a frame read back from a store into the spec's column order and UTC times."""
    if df is None or df.empty:
        return empty_frame(spec)
    out = df.reindex(columns=spec.column_names)
    for col, kind in spec.columns:
        if kind == "timestamp":
            out[col] = pd.to_datetime(out[col], utc=True)
        elif kind == "float":
            # Backends may return all-null columns untyped
            out[col] = pd.to_numeric(out[col]).astype("float64")
    return out.sort_values(list(spec.primary_key)).reset_index(drop=True)


def upsert(existing: pd.DataFrame | None, df: pd.DataFrame, spec: FeatureGroupSpec) -> pd.DataFrame:
    """Rows of `existing` replaced by `df` on the primary key (new keys appended)."""
    frames = [f for f in (existing, df) if f is not None and not f.empty]
    if not frames:
        return df
    combined = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    key = list(spec.primary_key)
    return combined.drop_duplicates(key, keep="last").reset_index(drop=True)


def _between(df: pd.DataFrame, col: str, start, end) -> pd.DataFrame:
    if df.empty:
        return df
    t = pd.to_datetime(df[col], utc=True)
    mask = pd.Series(True, index=df.index)
    if start is not None:
        mask &= t >= start
    if end is not None:
        mask &= t <= end
    return df[mask]


class MemoryStore:
    """Test double with Hopsworks' upsert semantics.

    With `delayed=True`, inserted rows are not readable until `make_visible()`,
    imitating the gap between a write and offline materialisation in Hopsworks.
    """

    def __init__(self, delayed: bool = False) -> None:
        self.delayed = delayed
        self.tables: dict[str, pd.DataFrame] = {}
        self.pending: dict[str, list[tuple[FeatureGroupSpec, pd.DataFrame]]] = {}
        self.feature_views: dict[str, FeatureViewSpec] = {}
        self.insert_calls: list[tuple[str, int]] = []

    def insert(self, spec: FeatureGroupSpec, df: pd.DataFrame) -> int:
        df = validate(df, spec)
        self.insert_calls.append((spec.name, len(df)))
        if self.delayed:
            self.pending.setdefault(spec.name, []).append((spec, df))
        else:
            self._upsert(spec, df)
        return len(df)

    def _upsert(self, spec: FeatureGroupSpec, df: pd.DataFrame) -> None:
        self.tables[spec.name] = upsert(self.tables.get(spec.name), df, spec)

    def make_visible(self) -> None:
        for items in self.pending.values():
            for spec, df in items:
                self._upsert(spec, df)
        self.pending.clear()

    def read(self, spec, start=None, end=None) -> pd.DataFrame:
        df = self.tables.get(spec.name)
        if df is None:
            return empty_frame(spec)
        return conform(_between(df, spec.event_time, start, end).copy(), spec)

    def ensure_feature_view(self, fv: FeatureViewSpec) -> None:
        self.feature_views[fv.name] = fv


class HopsworksStore:
    """Hopsworks Feature Store. Feature groups are offline (Delta/Hudi) with upsert."""

    def __init__(
        self,
        settings: Settings,
        suffix: str = "",
        *,
        read_attempts: int = 3,
        write_attempts: int = 3,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self.suffix = suffix
        self.read_attempts = read_attempts
        self.write_attempts = write_attempts
        self._sleep = sleep
        self._fs: Any = None
        self._project: Any = None
        self._groups: dict[str, Any] = {}

    def _spec(self, spec: FeatureGroupSpec) -> FeatureGroupSpec:
        return spec.with_suffix(self.suffix) if self.suffix else spec

    def connect(self) -> Any:
        if self._fs is None:
            self._project = login(self.settings)
            self._fs = self._project.get_feature_store()
        return self._fs

    def _existing(self, spec: FeatureGroupSpec) -> Any:
        """The saved feature group, or None when it does not exist yet. Other errors
        (network, permissions) propagate: they must not look like "no data"."""
        spec = self._spec(spec)
        if spec.name in self._groups:
            return self._groups[spec.name]
        fg = self.connect().get_feature_group(spec.name, version=spec.version)
        if fg:
            self._groups[spec.name] = fg
            return fg
        return None

    def _get_or_create(self, spec: FeatureGroupSpec) -> Any:
        """Existing group, or a new unsaved one (hsfs saves it on the first insert)."""
        fg = self._existing(spec)
        if fg is None:
            s = self._spec(spec)
            fg = self.connect().get_or_create_feature_group(
                name=s.name,
                version=s.version,
                description=s.description,
                primary_key=list(s.primary_key),
                event_time=s.event_time,
                online_enabled=False,
                statistics_config=False,
            )
        return fg

    def insert(self, spec: FeatureGroupSpec, df: pd.DataFrame, wait: bool = False) -> int:
        """Upsert `df`. Hopsworks storage sometimes fails for a moment ("Generic
        HdfsObjectStore error"); a failed write is retried, which is safe because rows are
        upserted on the primary key. After the last attempt StoreWriteError is raised."""
        df = validate(df, spec)
        if df.empty:
            return 0
        name = self._spec(spec).name
        last_error: Exception | None = None
        for attempt in range(self.write_attempts):
            try:
                fg = self._get_or_create(spec)  # again: a failed first write may have saved it
                fg.insert(df, write_options={"wait_for_job": wait})
            except Exception as exc:  # noqa: BLE001 - retried, then re-raised below
                last_error = exc
                self._groups.pop(name, None)
                log.warning("write %s failed (attempt %d): %s", name, attempt + 1, exc)
                if attempt + 1 < self.write_attempts:
                    self._sleep(2.0 * 2**attempt)
                continue
            self._groups[name] = fg  # saved now
            return len(df)
        raise StoreWriteError(
            f"writing {name} failed after {self.write_attempts} attempts: "
            f"{type(last_error).__name__}"
        )

    def read(self, spec, start=None, end=None) -> pd.DataFrame:
        """Rows with event time in [start, end]. A missing group reads as empty; a
        failed read is retried, then raises StoreReadError (never an empty frame,
        which pipelines would mistake for missing data)."""
        fg = self._existing(spec)
        if fg is None:
            return empty_frame(spec)
        feature = fg.get_feature(spec.event_time)
        cond = None
        for c in (
            feature >= _naive_utc(start) if start is not None else None,
            feature <= _naive_utc(end) if end is not None else None,
        ):
            if c is not None:
                cond = c if cond is None else cond & c
        last_error: Exception | None = None
        for attempt in range(self.read_attempts):
            query = fg.select_all() if cond is None else fg.select_all().filter(cond)
            try:
                return conform(query.read(dataframe_type="pandas"), spec)
            except Exception as exc:  # noqa: BLE001 - retried, then re-raised below
                last_error = exc
                log.warning("read %s failed (attempt %d): %s", spec.name, attempt + 1, exc)
                if attempt + 1 < self.read_attempts:
                    self._sleep(2.0 * 2**attempt)
        raise StoreReadError(
            f"reading {spec.name} failed after {self.read_attempts} attempts: "
            f"{type(last_error).__name__}"
        )

    def ensure_feature_view(self, fv: FeatureViewSpec) -> None:
        """Create the view once both groups exist (are saved); until then, skip."""
        features = self._existing(WEATHER_FEATURES)
        targets = self._existing(WEATHER_TARGETS)
        if features is None or targets is None:
            log.info("feature view %s deferred: feature groups not created yet", fv.name)
            return
        left = [TS, *fv.features, "window_complete", "imputed_flags"]
        right = [*fv.labels, "target_imputed_flags"]
        fv = fv.with_suffix(self.suffix)
        query = features.select(left).join(targets.select(right), on=[TS], join_type="left")
        self.connect().get_or_create_feature_view(
            name=fv.name,
            version=fv.version,
            description="Weather features joined with 24 h-ahead labels",
            query=query,
            labels=list(fv.labels),
            training_helper_columns=list(fv.helper_columns),
            inference_helper_columns=["window_complete", "imputed_flags"],
        )

    def check(self) -> dict[str, str]:
        """Read-only connectivity check: login, feature store, which groups exist."""
        fs = self.connect()
        report = {
            "project": str(getattr(self._project, "name", self.settings.hopsworks_project)),
            "feature_store": str(getattr(fs, "name", "?")),
        }
        for spec in FEATURE_GROUPS:
            s = self._spec(spec)
            report[f"{s.name}_v{s.version}"] = "exists" if self._existing(spec) else "not created"
        view = WEATHER_FV.with_suffix(self.suffix)
        found = self._feature_view(view)
        report[f"{view.name}_v{view.version}"] = "exists" if found else "not created"
        return report

    def _feature_view(self, view: FeatureViewSpec) -> Any:
        try:
            return self.connect().get_feature_view(view.name, version=view.version)
        except Exception:  # noqa: BLE001 - the client raises when a view does not exist
            return None

    def delete_groups(self) -> None:
        """Delete this store's feature view and groups. Only for suffixed (test) stores."""
        if not self.suffix:
            raise RuntimeError("refusing to delete production feature groups")
        view = self._feature_view(WEATHER_FV.with_suffix(self.suffix))
        if view is not None:  # first: it reads from the groups
            view.delete()
        for spec in FEATURE_GROUPS:
            fg = self._existing(spec)
            if fg is not None:
                fg.delete()
                self._groups.pop(self._spec(spec).name, None)


def _naive_utc(t: pd.Timestamp) -> datetime:
    """hsfs filters compare against naive datetimes interpreted as UTC."""
    return pd.Timestamp(t).tz_convert("UTC").tz_localize(None).to_pydatetime()

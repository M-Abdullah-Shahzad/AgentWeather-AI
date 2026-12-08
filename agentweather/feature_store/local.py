"""Feature Store on local disk: one Parquet file per feature group version.

Used when no Hopsworks project is configured (FEATURE_STORE_BACKEND=local): local
development, Docker Compose, and the API/dashboard reading what the pipeline wrote.
It keeps Hopsworks' semantics: validated writes, upserts on the primary key, and
event-time range reads. Unlike Hopsworks, writes are readable immediately.

Concurrency: one writer at a time. Each insert takes an exclusive lock file for the
group, rewrites the file to a temporary path and atomically replaces it, so readers
never see a half-written file and concurrent writers never lose each other's rows.
"""

import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from agentweather.feature_store.schemas import FeatureGroupSpec, FeatureViewSpec, validate
from agentweather.feature_store.store import _between, conform, empty_frame, upsert

LOCK_TIMEOUT_S = 120.0
# A lock older than this is left over from a crashed writer and may be broken
STALE_LOCK_S = 600.0


class LockTimeout(RuntimeError):
    """Another writer held the lock for longer than the timeout."""


@contextmanager
def file_lock(path: Path, timeout_s: float = LOCK_TIMEOUT_S, poll_s: float = 0.1) -> Iterator[None]:
    """Exclusive lock via O_CREAT|O_EXCL, which is atomic on every platform."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except PermissionError:
            # Windows: the previous holder's lock file is still being deleted
            if time.monotonic() >= deadline:
                raise LockTimeout(f"{path.name} is held by another writer") from None
            time.sleep(poll_s)
        except FileExistsError:
            try:
                age = time.time() - path.stat().st_mtime
            except FileNotFoundError:
                continue  # released between the two calls
            if age > STALE_LOCK_S:
                path.unlink(missing_ok=True)
                continue
            if time.monotonic() >= deadline:
                raise LockTimeout(f"{path.name} is held by another writer") from None
            time.sleep(poll_s)
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        yield
    finally:
        path.unlink(missing_ok=True)


def _replace(src: Path, dst: Path, attempts: int = 50, wait_s: float = 0.1) -> None:
    """Atomic rename. On Windows it fails while a reader has `dst` open; retry briefly."""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 == attempts:
                src.unlink(missing_ok=True)
                raise
            time.sleep(wait_s)


class LocalStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, spec: FeatureGroupSpec) -> Path:
        return self.root / f"{spec.name}_v{spec.version}.parquet"

    def _load(self, spec: FeatureGroupSpec) -> pd.DataFrame | None:
        path = self._path(spec)
        return pd.read_parquet(path) if path.exists() else None

    def insert(self, spec: FeatureGroupSpec, df: pd.DataFrame) -> int:
        df = validate(df, spec)
        if df.empty:
            return 0
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._path(spec)
        with file_lock(path.with_suffix(".lock")):
            combined = upsert(self._load(spec), df, spec)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            combined.to_parquet(tmp, index=False)
            _replace(tmp, path)
        return len(df)

    def read(self, spec: FeatureGroupSpec, start=None, end=None) -> pd.DataFrame:
        df = self._load(spec)
        if df is None:
            return empty_frame(spec)
        return conform(_between(df, spec.event_time, start, end), spec)

    def ensure_feature_view(self, fv: FeatureViewSpec) -> None:
        views = self.root / "feature_views"
        views.mkdir(parents=True, exist_ok=True)
        spec = {
            "name": fv.name,
            "version": fv.version,
            "features": list(fv.features),
            "labels": list(fv.labels),
            "helper_columns": list(fv.helper_columns),
        }
        (views / f"{fv.name}_v{fv.version}.json").write_text(json.dumps(spec, indent=1))

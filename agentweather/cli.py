"""Small read-only command line used by the Docker services.

    python -m agentweather.cli check-config   # loaded settings, secrets shown as set/unset
    python -m agentweather.cli collect        # one live collection run, summary only

Nothing here writes to Hopsworks; the feature pipeline entry points come later.
Output never contains credential values or raw source error messages (which can
include request URLs).
"""

import argparse
import logging
import sys

from agentweather.config import Settings

SECRET_FIELDS = {
    "openweather_api_key",
    "aqicn_api_token",
    "hopsworks_api_key",
    "groq_api_key",
    "gh_dispatch_token",
}


def _plain(value: object) -> object:
    getter = getattr(value, "get_secret_value", None)
    return getter() if callable(getter) else value


def describe_settings(s: Settings) -> dict[str, str]:
    """Setting name -> printable value; secrets become 'set' / 'unset'."""
    out: dict[str, str] = {}
    for name in type(s).model_fields:
        value = _plain(getattr(s, name))
        if name in SECRET_FIELDS:
            out[name] = "set" if value else "unset"
        else:
            out[name] = "" if value is None else str(value)
    return out


def status_category(status: str) -> str:
    """'error: HTTPError ... ?appid=...' -> 'error'. Drops details that may hold secrets."""
    return status.split(":", 1)[0].strip()


def cmd_check_config(s: Settings) -> int:
    for name, value in describe_settings(s).items():
        print(f"{name}={value}")
    if s.city_lat is None or s.city_lon is None:
        print("WARNING: CITY_LAT / CITY_LON are not set; 'collect' will fail.", file=sys.stderr)
        return 1
    return 0


def cmd_collect(s: Settings) -> int:
    from agentweather.features.fusion import fuse
    from agentweather.ingestion.collect import collect_live

    c = collect_live(s)
    for name, status in c.status.items():
        print(f"source {name}: {status_category(status)}")
    if not c.frames:
        print("no source returned data", file=sys.stderr)
        return 1
    fused = fuse(c.frames)
    print(f"fused rows={len(fused)} columns={len(fused.columns)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentweather")
    parser.add_argument("command", choices=["check-config", "collect"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    # Source-failure warnings can quote request URLs (with API keys); the per-source
    # status printed by `collect` reports failures without the details.
    logging.getLogger("agentweather.ingestion").setLevel(logging.ERROR)
    s = Settings()
    return cmd_check_config(s) if args.command == "check-config" else cmd_collect(s)


if __name__ == "__main__":
    raise SystemExit(main())

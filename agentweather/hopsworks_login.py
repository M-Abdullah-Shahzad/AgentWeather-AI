"""One way to log in to Hopsworks, shared by the Feature Store and the Model Registry."""

from typing import Any

from agentweather.config import Settings


def login(settings: Settings) -> Any:
    """The Hopsworks project. The host is always passed explicitly: without it the client
    reads HOPSWORKS_HOST from the environment, where GitHub Actions and Docker Compose set
    an unset variable to an empty string, which the client then fails to connect to."""
    key = settings.hopsworks_api_key.get_secret_value()
    if not key or not settings.hopsworks_project:
        raise RuntimeError("HOPSWORKS_API_KEY and HOPSWORKS_PROJECT must be set")
    import hopsworks  # heavy; only needed when talking to Hopsworks

    host = settings.hopsworks_host or hopsworks.constants.HOSTS.SAAS_HOST
    return hopsworks.login(project=settings.hopsworks_project, api_key_value=key, host=host)

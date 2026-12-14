"""Static checks on the feature-pipeline workflow (text-based: no YAML dependency)."""

import re
from pathlib import Path

import pytest

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/feature-pipeline.yml"

# The Docker test image ships the package and tests, not .github/
pytestmark = pytest.mark.skipif(not WORKFLOW.exists(), reason="workflow file not present")


def _steps(text: str) -> list[str]:
    """Each step's text, from its `- ` line to the next one."""
    body = text.split("\n    steps:\n", 1)[1]
    return re.split(r"\n(?=      - )", body)


def test_secrets_only_reach_the_steps_that_use_them():
    text = WORKFLOW.read_text(encoding="utf-8")
    job_env = text.split("\n    steps:\n", 1)[0]
    assert "secrets." not in job_env  # not exposed to checkout or dependency install
    by_name = {}
    for step in _steps(text):
        name = re.search(r"name: (.+)", step)
        by_name[name.group(1) if name else step.split("\n", 1)[0]] = step
    assert "secrets." not in by_name["Install pipeline dependencies"]
    assert "secrets.HOPSWORKS_API_KEY" in by_name["Run"]


def test_no_expressions_inside_run_scripts():
    # ${{ }} in a run: block is pasted into the shell before it runs
    for step in _steps(WORKFLOW.read_text(encoding="utf-8")):
        if "run:" in step:
            assert "${{" not in step.split("run:", 1)[1]

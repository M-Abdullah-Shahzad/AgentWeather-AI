"""Static checks on the feature-pipeline workflow (text-based: no YAML dependency)."""

import re
from pathlib import Path

import pytest

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/feature-pipeline.yml"
TRAINING_WORKFLOW = (
    Path(__file__).resolve().parents[1] / ".github/workflows/training-pipeline.yml"
)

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
    assert "secrets.GROQ_API_KEY" not in by_name["Run"]
    assert "secrets.GROQ_API_KEY" in by_name["Run weather intelligence agents"]


def test_no_expressions_inside_run_scripts():
    # ${{ }} in a run: block is pasted into the shell before it runs
    for step in _steps(WORKFLOW.read_text(encoding="utf-8")):
        if "run:" in step:
            assert "${{" not in step.split("run:", 1)[1]


def test_training_workflow_keeps_secrets_out_of_install_and_shell_scripts():
    text = TRAINING_WORKFLOW.read_text(encoding="utf-8")
    job_env = text.split("\n    steps:\n", 1)[0]
    assert "secrets." not in job_env
    by_name = {}
    for step in _steps(text):
        name = re.search(r"name: (.+)", step)
        by_name[name.group(1) if name else step.split("\n", 1)[0]] = step
    assert "secrets." not in by_name["Install pipeline dependencies"]
    assert "secrets.HOPSWORKS_API_KEY" in by_name["Train full model suite"]
    assert "secrets.GROQ_API_KEY" in by_name["Run weather intelligence agents"]
    for step in _steps(text):
        if "run:" in step:
            assert "${{" not in step.split("run:", 1)[1]


def test_all_workflow_actions_are_pinned_to_full_commit_shas():
    workflows = WORKFLOW.parent.glob("*.yml")
    for workflow in workflows:
        for line in workflow.read_text(encoding="utf-8").splitlines():
            if "uses:" in line:
                assert re.search(r"uses:\s+[^@\s]+@[0-9a-f]{40}(?:\s+#|$)", line), (
                    workflow.name,
                    line,
                )


def test_scheduled_pipelines_install_torch_for_the_lstm_family():
    root = WORKFLOW.parents[2]
    for workflow in (WORKFLOW, TRAINING_WORKFLOW):
        assert "pip install -r requirements-training.txt" in workflow.read_text(encoding="utf-8")
    assert re.search(r"^torch", (root / "requirements-training.txt").read_text(), re.M)


def test_dependency_audit_blocks_and_covers_every_installed_file():
    text = (WORKFLOW.parent / "ci.yml").read_text(encoding="utf-8")
    job = text.split("\n  docker:\n", 1)[0]
    audit = next(step for step in _steps(job) if "name: Audit dependencies" in step)
    for name in ("ci", "pipeline", "service", "training"):
        assert f"requirements-{name}.txt" in audit
    assert " requirements.txt" in audit
    assert "dashboard/requirements.txt" in audit
    assert 'exit "$failed"' in audit
    assert "--ignore-vuln" not in audit
    assert "continue-on-error" not in job


def test_training_and_serving_use_the_same_sklearn_minor_version():
    root = WORKFLOW.parents[2]
    pins = {
        re.search(r"^scikit-learn(\S+)", (root / name).read_text(encoding="utf-8"), re.M)[1]
        for name in ("requirements.txt", "requirements-pipeline.txt", "requirements-ci.txt")
    }
    assert len(pins) == 1 and "<" in pins.pop()


def test_audit_is_a_job_that_branch_protection_can_require():
    text = (WORKFLOW.parent / "ci.yml").read_text(encoding="utf-8")
    audit = text.split("\n  dependency-audit:\n", 1)[1].split("\n  docker:\n", 1)[0]
    assert "pip-audit -r" in audit and 'exit "$failed"' in audit
    for weakener in ("--ignore-vuln", "continue-on-error", "|| true", "\n    if:"):
        assert weakener not in audit


def test_the_drift_agent_needs_no_personal_token():
    for path in (WORKFLOW, TRAINING_WORKFLOW):
        text = path.read_text(encoding="utf-8")
        assert "secrets.GH_DISPATCH_TOKEN" not in text
        assert "GH_DISPATCH_TOKEN: ${{ github.token }}" in text
        permissions = re.search(r"^permissions:\n((?:  .*\n)+)", text, re.M)[1]
        granted = re.findall(r"^  (\w[\w-]*): (\w+)", permissions, re.M)
        assert dict(granted) == {"contents": "read", "actions": "write", "issues": "write"}


def test_every_requirements_file_installs_the_locked_versions():
    root = WORKFLOW.parents[2]
    names = [
        *(p for p in root.glob("requirements*.txt")), root / "dashboard" / "requirements.txt",
    ]
    for path in names:
        text = path.read_text(encoding="utf-8")
        assert re.search(r"^-c (\.\./)?constraints\.txt", text, re.M) or "\n-r requ" in (
            "\n" + text
        ), path.name
    pins = [
        line for line in (root / "constraints.txt").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    assert len(pins) > 50
    assert all(re.fullmatch(r"[A-Za-z0-9._-]+==[A-Za-z0-9._+]+", pin) for pin in pins)


def test_long_running_containers_get_only_the_settings_they_use():
    text = (WORKFLOW.parents[2] / "docker-compose.yml").read_text(encoding="utf-8")
    services = text.split("\nservices:\n", 1)[1]
    api = services.split("\n  api:\n", 1)[1].split("\n  dashboard:\n", 1)[0]
    dashboard = services.split("\n  dashboard:\n", 1)[1].split("\n  test:\n", 1)[0]
    for service in (api, dashboard):
        assert "env_file" not in service
        for secret in ("OPENWEATHER_API_KEY", "AQICN_API_TOKEN", "GH_DISPATCH_TOKEN"):
            assert secret not in service
    assert "GROQ_API_KEY" not in api

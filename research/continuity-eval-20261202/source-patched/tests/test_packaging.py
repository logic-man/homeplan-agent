"""Distribution checks: installation must include the runtime resources."""
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def wheel_contents(tmp_path_factory):
    work = tmp_path_factory.mktemp("distribution")
    for name in ("pyproject.toml", "README.md"):
        shutil.copy2(ROOT / name, work / name)
    shutil.copytree(ROOT / "homeplan_agent", work / "homeplan_agent",
                    ignore=shutil.ignore_patterns("__pycache__", "outputs", "*.pyc"))
    # Include a dummy tests package to catch overly broad package discovery.
    (work / "tests").mkdir()
    (work / "tests" / "test_example.py").write_text("", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-c",
         "from setuptools.build_meta import build_wheel; build_wheel('dist')"],
        cwd=work, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    with zipfile.ZipFile(next((work / "dist").glob("*.whl"))) as wheel:
        yield wheel


def test_runtime_resources_are_packaged(wheel_contents):
    names = set(wheel_contents.namelist())
    resources = [*ROOT.joinpath("homeplan_agent/prompts").glob("*.md"),
                 *ROOT.joinpath("homeplan_agent/data").glob("*.json"),
                 *ROOT.joinpath("homeplan_agent/data").glob("*.yaml"),
                 *ROOT.joinpath("homeplan_agent/pddl").glob("*.pddl")]
    assert resources
    for resource in resources:
        assert resource.relative_to(ROOT).as_posix() in names


def test_only_application_packages_are_distributed(wheel_contents):
    assert not any(name.startswith("tests/") for name in wheel_contents.namelist())
    assert "homeplan_agent/llm/mock_client.py" not in wheel_contents.namelist()


def test_yaml_dependency_is_declared(wheel_contents):
    metadata = next(n for n in wheel_contents.namelist() if n.endswith(".dist-info/METADATA"))
    text = wheel_contents.read(metadata).decode("utf-8").lower()
    assert any(line.startswith("requires-dist: pyyaml") for line in text.splitlines())

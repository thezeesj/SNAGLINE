"""Exercise the offline example without a collector or optional dependencies."""

import json
import runpy
import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "otel_sink_example.py"


def test_offline_span_has_only_structural_attributes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", [str(EXAMPLE)])
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    assert json.loads(capsys.readouterr().out) == [
        {
            "name": "snagline.failure_risk",
            "attributes": {
                "episode_id": "example-1",
                "step_id": "step-3",
                "score": 0.85,
                "severity": "warning",
                "trigger": "loop",
                "timestamp": 1724600000.5,
            },
        }
    ]


def test_endpoint_without_the_extra_explains_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "opentelemetry.sdk.trace", None)
    monkeypatch.setattr(
        sys, "argv", [str(EXAMPLE), "--endpoint", "http://localhost:4318/v1/traces"]
    )
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(EXAMPLE), run_name="__main__")
    assert exc.value.code == 2
    assert "pip install 'snagline[otel]'" in capsys.readouterr().err

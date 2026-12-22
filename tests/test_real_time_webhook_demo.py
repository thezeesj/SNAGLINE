"""The live webhook demo must not fetch URLs supplied by a model."""

import runpy
from pathlib import Path
from unittest.mock import patch

import pytest


def test_flaky_api_simulates_failure_without_network() -> None:
    module = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples/real_time_webhook_demo.py")
    )
    with patch("urllib.request.urlopen") as urlopen:
        for url in ("http://127.0.0.1/admin", "https://example.invalid"):
            with pytest.raises(TimeoutError, match="Simulated API timeout"):
                module["_flaky_api"](url)
        urlopen.assert_not_called()

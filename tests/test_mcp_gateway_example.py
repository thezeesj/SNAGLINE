"""The MCP gateway example runs offline, shows allow and deny, and never leaks secrets."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "examples" / "mcp_gateway_example.py"


def _run_example() -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    src = str(REPO / "src")
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in [*env.get("PYTHONPATH", "").split(os.pathsep), src] if p
    )
    return subprocess.run(
        [sys.executable, str(SCRIPT)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def test_mcp_gateway_example_shows_allow_deny_and_clean_audit() -> None:
    result = _run_example()
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "[ALLOW] benign read" in out
    assert "[DENY ] agent-scoped deny" in out
    assert "[DENY ] denied shell" in out
    assert "records=5 chain_valid=True" in out
    # The bearer token passed to the gateway must not reach the printed output.
    assert "sk-demo-0123456789abcdef" not in out
    assert "Traceback" not in result.stderr

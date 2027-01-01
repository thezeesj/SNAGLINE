"""CLI smoke tests for the top-level ``main()`` dispatch (issue #11 coverage)."""

from __future__ import annotations

import dataclasses
import io
import json
from argparse import Namespace
from pathlib import Path
from typing import Any, cast

import pytest

from snagline.cli import _event_to_json, main
from snagline.config import Config
from snagline.events import StepEvent
from snagline.sinks.base import AlertSink
from snagline.sinks.dedup import DedupSink
from snagline.sinks.pagerduty import PagerDutySink
from snagline.sinks.slack import SlackSink


def _args(**kw):
    base = dict(
        sink="console",
        webhook_url=None,
        slack_url=None,
        pagerduty_key=None,
        pagerduty_source="snagline",
        min_severity=None,
        cooldown_seconds=0.0,
    )
    base.update(kw)
    return Namespace(**base)


def test_build_sinks_console_default():
    from snagline.cli import _build_sinks
    from snagline.sinks.console import ConsoleSink

    sinks = _build_sinks(_args(), Config())
    assert len(sinks) == 1
    assert isinstance(sinks[0], ConsoleSink)


def test_build_sinks_slack_and_pagerduty():
    from snagline.cli import _build_sinks

    assert isinstance(
        _build_sinks(
            _args(
                sink="slack",
                slack_url="https://hooks.slack.com/services/T000/B000/secret",
            ),
            Config(),
        ).pop(),
        SlackSink,
    )
    assert isinstance(
        _build_sinks(_args(sink="pagerduty", pagerduty_key="k"), Config()).pop(),
        PagerDutySink,
    )


def test_build_sinks_requires_url():
    import pytest

    from snagline.cli import _build_sinks

    with pytest.raises(SystemExit) as exc:
        _build_sinks(_args(sink="slack"), Config())
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        _build_sinks(_args(sink="pagerduty"), Config())
    assert exc.value.code == 2


def test_build_sinks_invalid_pagerduty_source_is_clean_config_error(capsys):
    from snagline.cli import _build_sinks

    with pytest.raises(SystemExit) as exc:
        _build_sinks(
            _args(sink="pagerduty", pagerduty_key="k", pagerduty_source=" "),
            Config(),
        )
    assert exc.value.code == 2
    assert "source must be a non-empty" in capsys.readouterr().err


def test_watch_blank_heartbeat_is_clean_config_error(capsys) -> None:
    assert main(["watch", "--heartbeat", "   "]) == 2
    assert "non-empty path" in capsys.readouterr().err


def test_build_sinks_cooldown_wraps():
    from snagline.cli import _build_sinks

    sinks = _build_sinks(_args(sink="console", cooldown_seconds=60.0), Config())
    assert len(sinks) == 1
    assert isinstance(sinks[0], DedupSink)


def test_watch_composes_single_dedup_layer(monkeypatch, tmp_path):
    """Regression for #152: ``watch`` must not re-wrap ``_build_sinks`` output
    in a second DedupSink. The builder is the single wrap choke point, so
    watch and serve compose identically: exactly one layer around the console
    sink."""
    import snagline.cli as cli

    traj = tmp_path / "t.jsonl"
    _write_healthy_trajectory(traj)

    captured = {}
    real_default = cli.Monitor.default

    class SpyMonitor(cli.Monitor):
        @classmethod
        def default(cls, *a, **kw):
            captured["sinks"] = kw.get("sinks")
            return real_default(*a, **kw)

    monkeypatch.setattr(cli, "Monitor", SpyMonitor)

    assert main(["watch", "--file", str(traj), "--cooldown-seconds", "60"]) == 0

    sinks = captured["sinks"]
    assert sinks is not None, "watch must construct its Monitor with explicit sinks"
    assert len(sinks) == 1
    assert isinstance(sinks[0], DedupSink)
    # Exactly ONE layer: the wrapped sink is the console escalation itself,
    # not another DedupSink.
    from snagline.sinks.console import ConsoleSink

    assert isinstance(sinks[0]._sink, ConsoleSink)


def test_main_watch_slack_missing_url_exits_2():
    assert main(["watch", "--sink", "slack"]) == 2


def _write_healthy_trajectory(path):
    import json as _json

    rows = [
        {
            "step_id": str(i),
            "episode_id": "ep",
            "timestamp": 1.0 + i,
            "action_type": "tool_call",
            "action_signature": "SIG",
            "tool_name": "search",
            "latency_ms": 100.0 + i,
        }
        for i in range(5)
    ]
    path.write_text("\n".join(_json.dumps(r) for r in rows) + "\n")


def test_main_baseline_store_and_list(tmp_path):
    traj = tmp_path / "h.jsonl"
    _write_healthy_trajectory(traj)
    store_dir = tmp_path / "store"
    assert (
        main(
            [
                "baseline",
                str(traj),
                "--store-dir",
                str(store_dir),
                "--tenant",
                "acme",
            ]
        )
        == 0
    )
    # Version was stored and is listed.
    assert (
        main(
            [
                "baseline",
                str(traj),
                "--store-dir",
                str(store_dir),
                "--tenant",
                "acme",
                "--list-versions",
            ]
        )
        == 0
    )


def test_main_replay_quiet_and_summary(capsys, tmp_path):
    traj = tmp_path / "t.jsonl"
    traj.write_text(
        "\n".join(
            json.dumps(
                {
                    "step_id": str(i),
                    "episode_id": "ep-cli",
                    "timestamp": 1.0,
                    "action_type": "tool_call",
                    "action_signature": "SIG",
                }
            )
            for i in range(3)
        )
        + "\n"
    )
    assert main(["replay", str(traj), "--quiet", "--summary"]) == 0
    err = capsys.readouterr().err
    assert "replayed 3 steps" in err
    assert "risk(s) emitted" in err


def test_main_replay_skips_malformed_lines(capsys, tmp_path):
    traj = tmp_path / "bad.jsonl"
    traj.write_text(
        json.dumps(
            {
                "step_id": "0",
                "episode_id": "ep-cli",
                "timestamp": 1.0,
                "action_type": "tool_call",
                "action_signature": "SIG",
            }
        )
        + "\n"
        + "this is not json\n"
    )
    assert main(["replay", str(traj)]) == 0
    err = capsys.readouterr().err
    assert "skipping malformed line" in err


def test_main_bench_runs():
    assert main(["bench"]) == 0


def _fake_bench_stats():
    return {"n": 10, "median_us": 1.5, "p99_us": 2.5}


def test_bench_warns_on_stderr_when_system_load_is_high(monkeypatch, capsys):
    # Issue #1086: timings taken on a loaded machine must say so, on
    # stderr only, while still printing the metrics and exiting 0.
    import sys

    import snagline.cli as cli

    monkeypatch.setitem(sys.modules, "benchmarks.overhead_benchmark", None)
    monkeypatch.setattr(cli, "_inline_benchmark", _fake_bench_stats)
    monkeypatch.setattr(cli, "_system_load", lambda: (18.16, 8))

    assert cli._cmd_bench() == 0

    captured = capsys.readouterr()
    assert "system load is high (18.16 on 8 cores)" in captured.err
    assert "not comparable" in captured.err
    assert "snagline overhead benchmark" in captured.out
    assert "warning" not in captured.out


def test_bench_is_quiet_when_system_load_is_low(monkeypatch, capsys):
    import sys

    import snagline.cli as cli

    monkeypatch.setitem(sys.modules, "benchmarks.overhead_benchmark", None)
    monkeypatch.setattr(cli, "_inline_benchmark", _fake_bench_stats)
    monkeypatch.setattr(cli, "_system_load", lambda: (0.40, 8))

    assert cli._cmd_bench() == 0
    assert capsys.readouterr().err == ""


def test_bench_load_warning_degrades_without_load_average():
    from snagline.cli import _bench_load_warning

    # Platforms without os.getloadavg report None; that must stay silent,
    # and a load of exactly one task per core is not a warning either.
    assert _bench_load_warning([None, None]) is None
    assert _bench_load_warning([(8.0, 8), None]) is None
    assert _bench_load_warning([None, (9.0, 8)]) is not None


def test_system_load_counts_available_cpus(monkeypatch):
    import snagline.cli as cli

    monkeypatch.setattr(cli.os, "getloadavg", lambda: (3.0, 0.0, 0.0), raising=False)
    monkeypatch.setattr(cli.os, "sched_getaffinity", lambda pid: {0, 1}, raising=False)
    assert cli._system_load() == (3.0, 2)


def test_main_hook_forwards_to_out(tmp_path, monkeypatch):
    out = tmp_path / "out.jsonl"
    payload = json.dumps(
        {
            "hook_event_name": "PostToolUse",
            "session_id": "sess-cli",
            "tool_use_id": "tu-1",
            "tool_name": "search",
            "tool_input": {"q": "cat"},
        }
    )
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))
    assert main(["hook", "--out", str(out)]) == 0
    assert out.exists()
    assert json.loads(out.read_text().splitlines()[0])["episode_id"] == "sess-cli"


def test_main_hook_with_no_destination_warns_on_stderr_and_exits_zero(
    monkeypatch, capsys
):
    """A hook wired without --url or --out must surface the silent local-ingest
    fallback so the misconfiguration is discoverable (issue #1091)."""
    payload = json.dumps(
        {
            "hook_event_name": "PostToolUse",
            "session_id": "sess-cli",
            "tool_use_id": "tu-1",
            "tool_name": "search",
            "tool_input": {"q": "cat"},
        }
    )
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))

    assert main(["hook"]) == 0

    err = capsys.readouterr().err
    assert "no --url or --out given" in err
    assert "local Monitor" in err


def test_main_hook_with_out_does_not_emit_no_destination_warning(
    tmp_path, monkeypatch, capsys
):
    """--out is a real destination; the no-destination warning must stay silent."""
    out = tmp_path / "out.jsonl"
    payload = json.dumps(
        {
            "hook_event_name": "PostToolUse",
            "session_id": "sess-cli",
            "tool_use_id": "tu-1",
            "tool_name": "search",
            "tool_input": {"q": "cat"},
        }
    )
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))

    assert main(["hook", "--out", str(out)]) == 0

    err = capsys.readouterr().err
    assert "no --url or --out given" not in err


def test_main_hook_with_url_does_not_emit_no_destination_warning(monkeypatch, capsys):
    """--url is a real destination; the no-destination warning must stay silent."""
    payload = json.dumps(
        {
            "hook_event_name": "PostToolUse",
            "session_id": "sess-cli",
            "tool_use_id": "tu-1",
            "tool_name": "search",
            "tool_input": {"q": "cat"},
        }
    )
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))
    # Avoid a real network POST; the destination branch only needs to run.
    monkeypatch.setattr("snagline.cli.bounded_post", lambda *args, **kwargs: None)

    assert main(["hook", "--url", "http://example.invalid/sink"]) == 0

    err = capsys.readouterr().err
    assert "no --url or --out given" not in err


def test_main_serve_check_config_valid_exits_zero_without_serving(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    started: list = []
    monkeypatch.setattr(
        "snagline.server.http_server.serve", lambda *a, **k: started.append(1)
    )
    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(json.dumps({"server_read_timeout": 12.5}), encoding="utf-8")
    policy_path = tmp_path / "policy.json"
    policy_path.write_text("{}", encoding="utf-8")

    code = main(
        [
            "--config",
            str(cfg_file),
            "serve",
            "--check-config",
            "--policy",
            str(policy_path),
            "--max-body-bytes",
            "4096",
            "--max-risks",
            "7",
        ]
    )

    assert code == 0
    assert started == []
    captured = capsys.readouterr()
    assert "listening on" not in captured.err
    assert "configuration OK" in captured.out


def test_main_serve_check_config_invalid_policy_path_exits_two(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    started: list = []
    monkeypatch.setattr(
        "snagline.server.http_server.serve", lambda *a, **k: started.append(1)
    )
    missing = tmp_path / "missing-policy.json"

    code = main(["serve", "--check-config", "--policy", str(missing)])

    assert code == 2
    assert started == []
    err = capsys.readouterr().err
    assert f"cannot load --policy {missing}" in err
    assert "listening on" not in err


def test_main_serve_check_config_invalid_tls_pairing_exits_two(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    started: list = []
    monkeypatch.setattr(
        "snagline.server.http_server.serve", lambda *a, **k: started.append(1)
    )

    code = main(["serve", "--check-config", "--keyfile", "/t/key.pem"])

    assert code == 2
    assert started == []
    err = capsys.readouterr().err
    assert "--keyfile requires --certfile" in err
    assert "listening on" not in err


def test_main_serve_check_config_invalid_port_exits_two(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    started: list = []
    monkeypatch.setattr(
        "snagline.server.http_server.serve", lambda *a, **k: started.append(1)
    )

    code = main(["serve", "--check-config", "--port", "70000"])

    assert code == 2
    assert started == []
    err = capsys.readouterr().err
    assert "--port must be between 0 and 65535" in err
    assert "listening on" not in err


def test_main_serve_check_config_invalid_max_body_bytes_exits_two(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    started: list = []
    monkeypatch.setattr(
        "snagline.server.http_server.serve", lambda *a, **k: started.append(1)
    )

    code = main(["serve", "--check-config", "--max-body-bytes", "0"])

    assert code == 2
    assert started == []
    err = capsys.readouterr().err
    assert "--max-body-bytes must be a positive number" in err
    assert "listening on" not in err


def test_main_serve_starts_server(monkeypatch):
    started: dict = {}

    def _fake_serve(monitor, host="127.0.0.1", port=8787, **kwargs):
        started["ok"] = (host, port)
        started["kwargs"] = kwargs

    monkeypatch.delenv("SNAGLINE_SERVE_AUTH_TOKEN", raising=False)
    monkeypatch.setattr("snagline.server.http_server.serve", _fake_serve)
    assert main(["serve"]) == 0
    assert started.get("ok") == ("127.0.0.1", 8787)
    # Defaults: no token, 1 MB body cap, 1000 retained risks, 30 s timeout, no TTL.
    assert started["kwargs"] == {
        "auth_token": None,
        "max_body_bytes": 1_000_000,
        "max_risks": 1000,
        # Issue #240: the layered Config defaults are forwarded, not None.
        # read_timeout 30.0 / episode_ttl None are the Config defaults, and
        # metrics_format now flows through too.
        "metrics_format": "prometheus",
        "read_timeout": 30.0,
        "episode_ttl_seconds": None,
    }


def test_main_serve_warns_when_no_policy_is_set(monkeypatch, capsys, tmp_path):
    """Issue #1087: starting serve without --policy warns on stderr, the
    same way a missing --auth-token does; with --policy it stays quiet."""
    monkeypatch.delenv("SNAGLINE_SERVE_AUTH_TOKEN", raising=False)
    monkeypatch.setattr("snagline.server.http_server.serve", lambda *a, **k: None)
    assert main(["serve"]) == 0
    assert "no --policy set" in capsys.readouterr().err

    policy_path = tmp_path / "policy.json"
    policy_path.write_text("{}", encoding="utf-8")
    assert main(["serve", "--policy", str(policy_path)]) == 0
    assert "no --policy set" not in capsys.readouterr().err


def test_main_serve_passes_auth_token_and_limits(monkeypatch):
    """Regression: serve() accepted auth_token/max_body_bytes but the CLI had no
    flags for them, so a token could not be set from the command line at all."""
    started: dict = {}

    def _fake_serve(monitor, host="127.0.0.1", port=8787, **kwargs):
        started.update(kwargs)

    monkeypatch.setattr("snagline.server.http_server.serve", _fake_serve)
    assert (
        main(
            [
                "serve",
                "--auth-token",
                "s3cret",
                "--max-body-bytes",
                "4096",
                "--max-risks",
                "7",
            ]
        )
        == 0
    )
    assert started["auth_token"] == "s3cret"
    assert started["max_body_bytes"] == 4096
    assert started["max_risks"] == 7


def test_main_serve_passes_security_policy_path(monkeypatch, tmp_path):
    started: dict = {}

    def _fake_serve(monitor, **kwargs):
        started.update(kwargs)

    policy_path = tmp_path / "policy.json"
    policy_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr("snagline.server.http_server.serve", _fake_serve)
    assert main(["serve", "--policy", str(policy_path)]) == 0
    assert started["policy_path"] == str(policy_path)


@pytest.mark.parametrize("content", [None, "{not json", "[]"])
def test_main_serve_rejects_a_missing_or_invalid_policy(
    monkeypatch, capsys, tmp_path, content
):
    """``serve --policy`` must fail at startup (exit 2), not 500 per request."""
    started: list = []
    monkeypatch.setattr(
        "snagline.server.http_server.serve", lambda *a, **k: started.append(1)
    )
    policy_path = tmp_path / "policy.json"
    if content is not None:
        policy_path.write_text(content, encoding="utf-8")
    assert main(["serve", "--policy", str(policy_path)]) == 2
    assert "--policy" in capsys.readouterr().err
    assert started == []


@pytest.mark.parametrize("bad", [0, -1, -1_000_000])
def test_main_serve_rejects_a_non_positive_max_body_bytes(monkeypatch, capsys, bad):
    """``--max-body-bytes 0`` rejects every POST with 413: the cap is compared
    with a strict ``>``, so 0 (or any negative) admits no body at all. The
    sidecar would have come up green on /health while dropping 100% of
    telemetry, so the CLI must refuse before the banner (issue #394)."""
    started: dict = {}

    def _fake_serve(monitor, host="127.0.0.1", port=8787, **kwargs):
        started.update(kwargs)

    monkeypatch.setattr("snagline.server.http_server.serve", _fake_serve)

    code = main(["serve", "--max-body-bytes", str(bad)])
    assert code == 2, "a non-positive cap must be a startup error, not accepted"
    assert not started, "serve() must not have been started for a bad cap"
    err = capsys.readouterr().err
    assert "--max-body-bytes" in err
    # The trap the issue calls out: 0 disables the *neighbouring* knob, so the
    # message must say there is no unlimited value here.
    assert "unlimited" in err


def test_main_serve_rejects_negative_max_risks(capsys, monkeypatch):
    """Negative --max-risks is rejected before serve() is called (issue #668)."""
    started: dict = {}

    def _fake_serve(monitor, host="127.0.0.1", port=8787, **kwargs):
        started.update(kwargs)

    monkeypatch.setattr("snagline.server.http_server.serve", _fake_serve)

    code = main(["serve", "--max-risks", "-1"])
    assert code == 2
    assert not started
    err = capsys.readouterr().err
    assert "--max-risks must be non-negative" in err


def test_main_serve_reads_auth_token_from_the_environment(monkeypatch):
    """The token must be settable without putting it in argv, where every other
    process on the box can read it out of ps."""
    started: dict = {}

    def _fake_serve(monitor, host="127.0.0.1", port=8787, **kwargs):
        started.update(kwargs)

    monkeypatch.setattr("snagline.server.http_server.serve", _fake_serve)
    monkeypatch.setenv("SNAGLINE_SERVE_AUTH_TOKEN", "from-env")
    assert main(["serve"]) == 0
    assert started["auth_token"] == "from-env"


def test_main_serve_flag_beats_the_environment(monkeypatch):
    started: dict = {}

    def _fake_serve(monitor, host="127.0.0.1", port=8787, **kwargs):
        started.update(kwargs)

    monkeypatch.setattr("snagline.server.http_server.serve", _fake_serve)
    monkeypatch.setenv("SNAGLINE_SERVE_AUTH_TOKEN", "from-env")
    assert main(["serve", "--auth-token", "from-flag"]) == 0
    assert started["auth_token"] == "from-flag"


def test_main_serve_banner_redacts_the_halt_url(monkeypatch, capsys):
    """The --halt-forward banner must not echo a URL that can carry basic auth.

    A startup banner goes to stderr, which a supervisor captures -- journald,
    a container log, a redirected fd -- and that artifact outlives the
    process, so the credential would persist long after the operator stopped
    looking at the command line they typed (issue #390).
    """
    monkeypatch.setattr(
        "snagline.server.http_server.serve",
        lambda monitor, host="127.0.0.1", port=8787, **kw: None,
    )
    assert (
        main(
            [
                "serve",
                "--halt-forward",
                "https://halter:hunter@halt.example/pause",
            ]
        )
        == 0
    )
    err = capsys.readouterr().err
    assert "halt forwarding enabled" in err, "the banner must still be printed"
    assert "halter:hunter" not in err, "the credential must not be echoed"
    assert "halt.example" in err, "the host must stay identifiable"


def test_maybe_dedup_wraps_sinks_only_when_cooldown_set() -> None:
    from snagline.cli import _maybe_dedup
    from snagline.sinks.console import ConsoleSink

    plain = [ConsoleSink()]
    # No cooldown -> sinks returned unchanged.
    assert _maybe_dedup(cast(list[AlertSink], plain), 0.0) is plain
    assert _maybe_dedup(cast(list[AlertSink], plain), 0) is plain
    # Cooldown > 0 -> each sink wrapped in a DedupSink.
    wrapped = _maybe_dedup(cast(list[AlertSink], plain), 120.0)
    assert len(wrapped) == 1
    assert isinstance(wrapped[0], DedupSink)
    assert wrapped[0]._cooldown == 120.0


# --- --min-severity honored for webhook + validated (issue #248) ---------------


def test_build_sinks_webhook_receives_min_severity():
    from snagline.cli import _build_sinks
    from snagline.sinks.webhook import WebhookSink

    sink = _build_sinks(
        _args(sink="webhook", webhook_url="http://x", min_severity="critical"),
        Config(),
    ).pop()
    assert isinstance(sink, WebhookSink)
    assert sink._min == "critical", "webhook branch must consume --min-severity"


def test_build_sinks_console_receives_min_severity():
    # The default console sink must consume --min-severity too: #248 wired the
    # webhook/slack/pagerduty branches but left the default console branch
    # passing a bare ConsoleSink(), silently ignoring the operator's filter.
    from snagline.cli import _build_sinks
    from snagline.sinks.console import ConsoleSink

    sinks = _build_sinks(_args(sink="console", min_severity="critical"), Config())
    assert len(sinks) == 1 and isinstance(sinks[0], ConsoleSink)
    assert sinks[0]._min == "critical", "console branch must consume --min-severity"


def test_build_sinks_console_pair_min_severity_covers_logging_sink():
    # With --log-format json the console pair also carries a LoggingSink; the
    # filter must reach it too, or a json run leaks the info-level records the
    # console itself now drops.
    from snagline.cli import _build_sinks
    from snagline.sinks.console import ConsoleSink
    from snagline.sinks.logging_sink import LoggingSink

    sinks = _build_sinks(
        _args(sink="console", min_severity="warning"),
        Config(log_format="json"),
    )
    assert [type(s) for s in sinks] == [ConsoleSink, LoggingSink]
    assert all(getattr(s, "_min") == "warning" for s in sinks)


def test_min_severity_typo_exits_2(capsys):
    """A typo'd severity must fail loudly like other closed-set config values
    (#119 log_format, #93 policy), not quietly degrade the filter to warning."""
    import pytest

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "watch",
                "--sink",
                "slack",
                "--slack-url",
                "u",
                "--min-severity",
                "CRITICALL",
            ]
        )
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "invalid choice" in err, f"argparse should reject the typo, got: {err}"


def test_baseline_list_versions_without_trajectory_positional_arg(capsys, tmp_path):
    """Ensure snagline baseline --list-versions does not require a dummy trajectory positional arg (#704)."""
    store_dir = tmp_path / "store"
    store_dir.mkdir()

    # 1. Valid --list-versions with --store-dir but NO trajectory positional arg
    rc = main(["baseline", "--store-dir", str(store_dir), "--list-versions"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "no stored versions" in out

    # 2. --list-versions without --store-dir reports intended diagnostic and exits 2
    rc_no_store = main(["baseline", "--list-versions"])
    assert rc_no_store == 2
    err_no_store = capsys.readouterr().err
    assert "--list-versions requires --store-dir" in err_no_store

    # 3. Neither trajectory nor --list-versions reports required positional arg error and exits 2
    rc_missing = main(["baseline"])
    assert rc_missing == 2
    err_missing = capsys.readouterr().err
    assert "the following arguments are required: trajectory|retrain" in err_missing

    # 4. Only --store-dir without --list-versions and without trajectory exits 2
    rc_store_only = main(["baseline", "--store-dir", str(store_dir)])
    assert rc_store_only == 2
    err_store_only = capsys.readouterr().err
    assert "the following arguments are required: trajectory|retrain" in err_store_only


def test_validate_policy_missing_file_cli(capsys, tmp_path):
    """Ensure validate-policy on a non-existent file reports file not found and exits 2 (#764)."""
    missing_file = tmp_path / "non_existent_policy.yaml"
    rc = main(["validate-policy", str(missing_file)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "Security policy file not found" in err
    assert "Policy must be a mapping" not in err


def test_validate_policy_valid_file_cli(capsys, tmp_path):
    """Ensure validate-policy on a valid file succeeds and exits 0 (#764)."""
    valid_file = tmp_path / "valid_policy.json"
    valid_file.write_text(
        json.dumps({"version": "1.0", "name": "my_policy"}),
        encoding="utf-8",
    )
    rc = main(["validate-policy", str(valid_file)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Policy 'my_policy' (v1.0) is valid." in out


def test_main_hook_forwards_intent_to_out(tmp_path, monkeypatch):
    """Issue #763: `_event_to_json` enumerated the StepEvent fields by hand and
    was never updated when intent landed in #603, so an event ingested with an
    intent was re-emitted without one -- GoalDriftDetector was unreachable over
    `snagline hook --out/--url` for exactly the reason #226 describes."""
    out = tmp_path / "out.jsonl"
    # Already-canonical payload: the bridge accepts all 14 fields on the way in,
    # so this isolates what the forward path preserves.
    payload = json.dumps(
        {
            "step_id": "s-intent",
            "episode_id": "ep-intent",
            "timestamp": 1.0,
            "action_type": "plan_step",
            "action_signature": "SIG",
            "tool_name": "search",
            "intent": "find last quarter's invoices",
            "side_effect": False,
            "metadata": {"source": "test"},
        }
    )
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))
    assert main(["hook", "--out", str(out)]) == 0
    forwarded = json.loads(out.read_text().splitlines()[0])
    assert forwarded["intent"] == "find last quarter's invoices"
    # And the rest of the lossless claim still holds.
    assert forwarded["episode_id"] == "ep-intent"
    assert forwarded["side_effect"] is False
    assert forwarded["metadata"] == {"source": "test"}


def test_event_to_json_covers_every_step_event_field():
    # The enumeration is hand-maintained, so pin it to the dataclass: a field
    # added to StepEvent must be added here too or it is silently dropped on
    # --out/--url (intent was, #763; side_effect/metadata before it, #226).
    event = StepEvent(
        step_id="s",
        episode_id="e",
        timestamp=1.0,
        action_type="tool_call",
        action_signature="SIG",
        intent="no-op",
    )
    serialized = _event_to_json(event)
    assert set(serialized) == {f.name for f in dataclasses.fields(StepEvent)}


@pytest.mark.parametrize(
    ("agent_id", "decision", "exit_code"),
    [
        ("worker", "deny", 2),
        ("reviewer", "ask", 1),
        ("other", "allow", 0),
        (None, "allow", 0),
    ],
)
def test_eval_applies_agent_scoped_policy(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    agent_id: str | None,
    decision: str,
    exit_code: int,
) -> None:
    """The CLI must pass the selected agent through to real policy evaluation."""
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "version": "1.0",
                "default_decision": "allow",
                "agent_rules": {
                    "worker": {"denied_tools": ["Read"]},
                    "reviewer": {"ask_tools": ["Read"]},
                },
            }
        ),
        encoding="utf-8",
    )
    args = ["eval", "--tool", "Read", "--policy", str(policy), "--json"]
    if agent_id is not None:
        args.extend(["--agent-id", agent_id])

    assert main(args) == exit_code
    captured = capsys.readouterr()
    assert captured.err == ""
    assert json.loads(captured.out)["decision"] == decision


def _write_audit_log(path: Path, count: int = 3) -> None:
    from snagline.security_audit import SecurityAuditLog

    log = SecurityAuditLog(log_path=path)
    for i in range(count):
        log.append("deny", f"tool-{i}", policy_id="prod")


def test_verify_audit_valid_log_exits_zero_without_side_effects(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_file = tmp_path / "audit.jsonl"
    _write_audit_log(log_file)
    manifest = tmp_path / "audit.jsonl.manifest"
    log_before = log_file.read_bytes()
    manifest_before = manifest.read_bytes()
    mtime_before = log_file.stat().st_mtime_ns

    rc = main(["verify-audit", str(log_file)])

    assert rc == 0
    captured = capsys.readouterr()
    assert "is valid" in captured.out
    assert captured.err == ""
    assert log_file.read_bytes() == log_before
    assert manifest.read_bytes() == manifest_before
    assert log_file.stat().st_mtime_ns == mtime_before


def test_verify_audit_tampered_log_exits_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_file = tmp_path / "audit.jsonl"
    _write_audit_log(log_file)
    lines = log_file.read_text(encoding="utf-8").splitlines()
    lines[1] = json.dumps({**json.loads(lines[1]), "decision": "allow"})
    log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rc = main(["verify-audit", str(log_file)])

    assert rc == 1
    captured = capsys.readouterr()
    assert "INVALID" in captured.out
    assert "Hash mismatch" in captured.out
    assert captured.err == ""


def test_verify_audit_truncated_log_reports_manifest_mismatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_file = tmp_path / "audit.jsonl"
    _write_audit_log(log_file, count=5)
    manifest_text = (tmp_path / "audit.jsonl.manifest").read_text(encoding="utf-8")
    lines = log_file.read_text(encoding="utf-8").splitlines()

    truncated = tmp_path / "truncated.jsonl"
    truncated.write_text("\n".join(lines[:3]) + "\n", encoding="utf-8")
    (tmp_path / "truncated.jsonl.manifest").write_text(manifest_text, encoding="utf-8")

    rc = main(["verify-audit", str(truncated)])

    assert rc == 1
    captured = capsys.readouterr()
    assert "truncated" in captured.out
    assert "5 entries" in captured.out


def test_verify_audit_missing_file_exits_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "missing.jsonl"

    rc = main(["verify-audit", str(missing)])

    assert rc == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "not found" in captured.err
    assert str(missing) in captured.err


def test_verify_audit_unreadable_path_exits_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    log_file = tmp_path / "audit.jsonl"
    _write_audit_log(log_file)
    real_open = Path.open

    def deny_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == log_file:
            raise PermissionError("permission denied")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_open)

    rc = main(["verify-audit", str(log_file)])

    assert rc == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "cannot read" in captured.err
    assert str(log_file) in captured.err


def test_verify_audit_json_valid_and_invalid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_file = tmp_path / "audit.jsonl"
    _write_audit_log(log_file)

    assert main(["verify-audit", str(log_file), "--json"]) == 0
    valid_out = json.loads(capsys.readouterr().out)
    assert valid_out == {"path": str(log_file), "valid": True, "error": None}
    assert "tool-0" not in json.dumps(valid_out)

    lines = log_file.read_text(encoding="utf-8").splitlines()
    lines[0] = json.dumps({**json.loads(lines[0]), "decision": "allow"})
    log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert main(["verify-audit", str(log_file), "--json"]) == 1
    captured = capsys.readouterr()
    invalid_out = json.loads(captured.out)
    assert invalid_out["path"] == str(log_file)
    assert invalid_out["valid"] is False
    assert isinstance(invalid_out["error"], str)
    assert "Hash mismatch" in invalid_out["error"]
    assert "tool-0" not in captured.out
    assert captured.err == ""


def test_verify_audit_non_utf8_log_is_a_verification_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log_file = tmp_path / "audit.jsonl"
    log_file.write_bytes(b"\xff\xfe\x00not-utf8")

    rc = main(["verify-audit", str(log_file)])

    assert rc == 1
    captured = capsys.readouterr()
    assert "INVALID" in captured.out
    assert "UTF-8" in captured.out
    assert captured.err == ""


def test_verify_audit_requires_path_argument(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["verify-audit"])
    assert exc.value.code == 2
    assert "log_file" in capsys.readouterr().err

"""Route and authentication matrix across every shipped sidecar endpoint.

Each shipped route is exercised through one table: whether it is open, which
methods it serves, what it answers without a token or with a wrong token, that
both accepted credential headers work (with a case-insensitive Bearer scheme),
that query strings neither bypass auth nor change routing, that unsupported
methods follow the current route table after auth, and that a server built
without a token leaves every route open.
"""

from __future__ import annotations

import http.client
import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import ThreadingHTTPServer

import pytest

from snagline.monitor import Monitor
from snagline.server.http_server import _ROUTES, make_server

TOKEN = "matrix-secret-token"

_EVENT_BODY = json.dumps(
    {
        "step_id": "matrix-step",
        "episode_id": "matrix-episode",
        "timestamp": 1718300000.0,
        "action_type": "tool_call",
        "action_signature": "aaaa1111bbbb2222",
    }
).encode()
_HOOK_BODY = json.dumps(
    {
        "hook_event_name": "PostToolUse",
        "session_id": "matrix-session",
        "tool_use_id": "matrix-tool-use",
        "tool_name": "search",
        "tool_input": {"q": "matrix"},
    }
).encode()
_RISK_BODY = json.dumps(
    {
        "episode_id": "matrix-episode",
        "step_id": "matrix-step",
        "score": 0.9,
        "trigger": "loop",
        "detail": "matrix",
        "timestamp": 1.0,
    }
).encode()
_END_BODY = json.dumps({"episode_id": "matrix-episode"}).encode()
_EVAL_BODY = json.dumps({"tool_name": "Read", "action": "read"}).encode()

SHIPPED_ROUTES = frozenset(
    {
        "/health",
        "/metrics",
        "/events",
        "/hooks/claude-code",
        "/episodes/end",
        "/risks",
        "/security/eval",
        "/directive",
    }
)


@dataclass(frozen=True)
class RouteCase:
    path: str
    method: str
    body: bytes | None
    success_status: int

    @property
    def is_open_probe(self) -> bool:
        return self.path == "/health" and self.method in ("GET", "HEAD")


SUPPORTED_CASES = (
    RouteCase("/health", "GET", None, 200),
    RouteCase("/health", "HEAD", None, 200),
    RouteCase("/metrics", "GET", None, 200),
    RouteCase("/metrics", "HEAD", None, 200),
    RouteCase("/risks", "GET", None, 200),
    RouteCase("/risks", "HEAD", None, 200),
    RouteCase("/risks", "POST", _RISK_BODY, 202),
    RouteCase("/directive", "GET", None, 200),
    RouteCase("/directive", "HEAD", None, 200),
    RouteCase("/events", "POST", _EVENT_BODY, 202),
    RouteCase("/hooks/claude-code", "POST", _HOOK_BODY, 202),
    RouteCase("/episodes/end", "POST", _END_BODY, 200),
    RouteCase("/security/eval", "POST", _EVAL_BODY, 200),
)

AUTH_HEADERS = (
    ("bearer", {"Authorization": f"Bearer {TOKEN}"}),
    ("bearer-lower", {"Authorization": f"bearer {TOKEN}"}),
    ("bearer-upper", {"Authorization": f"BEARER {TOKEN}"}),
    ("x-token", {"X-Snagline-Token": TOKEN}),
)

BAD_AUTH_HEADERS: tuple[tuple[str, dict[str, str]], ...] = (
    ("missing", {}),
    ("wrong-bearer", {"Authorization": "Bearer wrong-token"}),
    ("wrong-x-token", {"X-Snagline-Token": "wrong-token"}),
    ("wrong-scheme", {"Authorization": f"Basic {TOKEN}"}),
)


def _start_server(auth_token: str | None) -> tuple[ThreadingHTTPServer, int]:
    server = make_server(
        Monitor([], []),
        host="127.0.0.1",
        port=0,
        auth_token=auth_token,
    )
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.01},
        daemon=True,
    )
    thread.start()
    return server, int(server.server_address[1])


@pytest.fixture(scope="module")
def token_port() -> Iterator[int]:
    server, port = _start_server(TOKEN)
    try:
        yield port
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture(scope="module")
def open_port() -> Iterator[int]:
    server, port = _start_server(None)
    try:
        yield port
    finally:
        server.shutdown()
        server.server_close()


def _request(
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        request_headers = dict(headers or {})
        if method == "POST":
            request_headers.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=body, headers=request_headers)
        resp = conn.getresponse()
        data = resp.read()
        return (
            resp.status,
            {key.lower(): value for key, value in resp.getheaders()},
            data,
        )
    finally:
        conn.close()


def _case_id(case: RouteCase) -> str:
    return f"{case.method} {case.path}"


def _expected_without_auth(case: RouteCase) -> int:
    return 200 if case.is_open_probe else 401


def _expected_unsupported_status(path: str) -> int:
    return 405 if path in _ROUTES else 404


@pytest.mark.parametrize("case", SUPPORTED_CASES, ids=_case_id)
@pytest.mark.parametrize(("header_id", "headers"), BAD_AUTH_HEADERS, ids=lambda v: v)
def test_supported_route_requires_token_unless_open_probe(
    token_port: int,
    case: RouteCase,
    header_id: str,
    headers: dict[str, str],
) -> None:
    status, _, body = _request(
        token_port, case.method, case.path, body=case.body, headers=headers
    )
    assert status == _expected_without_auth(case), (header_id, status, body)
    if case.method == "HEAD":
        assert body == b""


@pytest.mark.parametrize("case", SUPPORTED_CASES, ids=_case_id)
@pytest.mark.parametrize(("header_id", "headers"), AUTH_HEADERS, ids=lambda v: v)
def test_supported_route_accepts_valid_token_headers(
    token_port: int,
    case: RouteCase,
    header_id: str,
    headers: dict[str, str],
) -> None:
    status, _, body = _request(
        token_port, case.method, case.path, body=case.body, headers=headers
    )
    assert status == case.success_status, (header_id, status, body)
    if case.method == "HEAD":
        assert body == b""


def test_health_get_and_head_stay_open(token_port: int) -> None:
    for method in ("GET", "HEAD"):
        for path in ("/health", "/health?probe=1"):
            for headers in ({}, {"Authorization": "Bearer wrong-token"}):
                status, _, body = _request(token_port, method, path, headers=headers)
                assert status == 200, (method, path, headers, status, body)
                if method == "HEAD":
                    assert body == b""


@pytest.mark.parametrize("case", SUPPORTED_CASES, ids=_case_id)
def test_query_string_does_not_bypass_auth_or_change_routing(
    token_port: int, case: RouteCase
) -> None:
    path = f"{case.path}?probe=1&x=2"
    for headers in ({}, {"Authorization": "Bearer wrong-token"}):
        status, _, body = _request(
            token_port, case.method, path, body=case.body, headers=headers
        )
        assert status == _expected_without_auth(case), (headers, status, body)

    for _, headers in AUTH_HEADERS:
        status, _, body = _request(
            token_port, case.method, path, body=case.body, headers=headers
        )
        assert status == case.success_status, (headers, status, body)


@pytest.mark.parametrize("path", sorted(SHIPPED_ROUTES))
def test_unsupported_method_auth_matrix(token_port: int, path: str) -> None:
    expected_open = 405 if path == "/health" else 401
    for headers in (
        {},
        {"Authorization": "Bearer wrong-token"},
        {"X-Snagline-Token": "wrong-token"},
    ):
        status, _, body = _request(token_port, "PUT", path, headers=headers)
        assert status == expected_open, (headers, status, body)

    expected_authed = _expected_unsupported_status(path)
    for target in (path, f"{path}?probe=1"):
        status, response_headers, body = _request(
            token_port,
            "PUT",
            target,
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
        assert status == expected_authed, (target, status, body)
        if status == 405:
            assert "allow" in response_headers


@pytest.mark.parametrize("case", SUPPORTED_CASES, ids=_case_id)
def test_server_without_token_leaves_supported_routes_open(
    open_port: int, case: RouteCase
) -> None:
    status, _, body = _request(open_port, case.method, case.path, body=case.body)
    assert status == case.success_status, (status, body)
    if case.method == "HEAD":
        assert body == b""

    status, _, body = _request(
        open_port, case.method, f"{case.path}?probe=1", body=case.body
    )
    assert status == case.success_status, (status, body)


@pytest.mark.parametrize("path", sorted(SHIPPED_ROUTES))
def test_server_without_token_unsupported_method_matches_route_table(
    open_port: int, path: str
) -> None:
    expected = _expected_unsupported_status(path)
    for target in (path, f"{path}?probe=1"):
        status, response_headers, body = _request(open_port, "PUT", target)
        assert status == expected, (target, status, body)
        if status == 405:
            assert "allow" in response_headers


def test_matrix_covers_every_shipped_route() -> None:
    matrix_paths = {case.path for case in SUPPORTED_CASES}
    assert matrix_paths == set(SHIPPED_ROUTES)
    assert set(_ROUTES) <= matrix_paths
    get_paths = {case.path for case in SUPPORTED_CASES if case.method == "GET"}
    head_paths = {case.path for case in SUPPORTED_CASES if case.method == "HEAD"}
    assert get_paths == head_paths

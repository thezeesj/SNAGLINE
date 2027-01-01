"""The sidecar must answer HEAD on its probe routes and 405 (not 501) for
other methods on routes that exist, draining the body first (issue #433)."""

from __future__ import annotations

import http.client
import threading

import pytest

from snagline import Monitor
from snagline.server.http_server import make_server

# The methods each route accepts, as its 405 must list them.
ROUTE_METHODS = {
    "/health": {"GET", "HEAD"},
    "/metrics": {"GET", "HEAD"},
    "/risks": {"GET", "HEAD", "POST"},
    "/directive": {"GET", "HEAD"},
    "/events": {"POST"},
    "/hooks/claude-code": {"POST"},
    "/episodes/end": {"POST"},
    "/security/eval": {"POST"},
}


def _allow(headers) -> set[str]:
    return {method.strip() for method in headers.get("Allow", "").split(",")}


@pytest.fixture
def server():
    mon = Monitor.default()
    httpd = make_server(mon, host="127.0.0.1", port=0, auth_token=None)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield port
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def _request(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    # Mutating routes gate on a JSON content type (issue #388); the shipped
    # clients always send it, so mirror them here.
    if headers is None and method == "POST":
        headers = {"Content-Type": "application/json"}
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, resp.headers, data


# ------------------------------------------------------------ HEAD ----


@pytest.mark.parametrize("path", ["/health", "/metrics"])
def test_head_on_probe_routes_returns_200_not_501(server, path):
    status, headers, body = _request(server, "HEAD", path)
    assert status == 200, (status, body)
    # The whole point of HEAD: no body, same status.
    assert body == b""
    assert int(headers.get("Content-Length", 0)) >= 0


def test_head_health_advertises_the_same_length_as_get(server):
    get_status, get_headers, get_body = _request(server, "GET", "/health")
    head_status, head_headers, head_body = _request(server, "HEAD", "/health")
    assert get_status == head_status == 200
    assert head_body == b""
    # HEAD promises the same headers as GET, including the content length.
    assert head_headers.get("Content-Length") == get_headers.get("Content-Length")
    assert get_body != b""


def test_head_metrics_advertises_the_same_length_as_get(server):
    get_status, get_headers, get_body = _request(server, "GET", "/metrics")
    head_status, head_headers, head_body = _request(server, "HEAD", "/metrics")
    assert get_status == head_status == 200
    assert head_body == b""
    assert head_headers.get("Content-Length") == get_headers.get("Content-Length")
    assert get_body != b""


def test_head_unknown_route_is_a_404(server):
    status, _, body = _request(server, "HEAD", "/nope")
    assert status == 404, (status, body)


# ------------------------------------------------- other methods ----


@pytest.mark.parametrize("method", ["PUT", "DELETE", "PATCH", "OPTIONS", "FOO"])
@pytest.mark.parametrize("path", ROUTE_METHODS)
def test_other_method_on_a_known_route_is_405_not_501(server, method, path):
    status, headers, body = _request(server, method, path)
    assert status == 405, (status, body)
    assert _allow(headers) == ROUTE_METHODS[path]


@pytest.mark.parametrize(
    ("method", "path"),
    [
        (method, path)
        for path, allowed in ROUTE_METHODS.items()
        for method in ("GET", "HEAD", "POST")
        if method not in allowed
    ],
)
def test_wrong_get_head_or_post_on_a_known_route_is_405(
    server: int, method: str, path: str
) -> None:
    """These used to be 404, as if the route did not exist (issue #1342)."""
    status, headers, body = _request(server, method, path)
    assert status == 405, (status, body)
    assert _allow(headers) == ROUTE_METHODS[path]


def test_wrong_post_is_405_without_a_json_content_type_too(server: int) -> None:
    status, headers, _ = _request(server, "POST", "/directive", headers={})
    assert status == 405
    assert _allow(headers) == {"GET", "HEAD"}


@pytest.mark.parametrize(
    ("method", "path"), [("GET", "/events"), ("POST", "/directive")]
)
def test_wrong_get_or_post_drains_its_body_before_answering(
    server: int, method: str, path: str
) -> None:
    status, _, _ = _request(server, method, path, body=b"x" * (1024 * 1024))
    assert status == 405


@pytest.mark.parametrize(
    ("method", "path"), [("GET", "/events"), ("PUT", "/events"), ("POST", "/directive")]
)
def test_wrong_method_drains_a_chunked_body_too(
    server: int, method: str, path: str
) -> None:
    status, _, _ = _request(server, method, path, body=iter([b"x" * 4096] * 8))
    assert status == 405


@pytest.mark.parametrize(
    ("method", "path"),
    [("GET", "/events"), ("POST", "/directive"), ("GET", "/security/eval")],
)
def test_wrong_method_is_401_before_405_when_a_token_is_set(
    method: str, path: str
) -> None:
    """Without the token, a 405 must not tell which routes exist."""
    httpd = make_server(Monitor.default(), host="127.0.0.1", port=0, auth_token="t")
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    headers = {"Content-Type": "application/json"}
    try:
        port = httpd.server_address[1]
        assert _request(port, method, path, headers=headers)[0] == 401
        headers["Authorization"] = "Bearer t"
        assert _request(port, method, path, headers=headers)[0] == 405
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_other_method_on_an_unknown_route_is_still_404(server):
    status, _, body = _request(server, "PUT", "/nope")
    assert status == 404, (status, body)


def test_other_method_drains_its_body_before_answering(server):
    """A body-carrying method on a known route must not be RST'd before the
    status line is read."""
    body = b"x" * (1024 * 1024)  # 1 MiB: an unread body reliably trips a reset
    status, _, resp_body = _request(server, "PUT", "/events", body=body)
    assert status == 405, (status, resp_body)


def test_get_and_post_are_unchanged(server):
    assert _request(server, "GET", "/health")[0] == 200
    assert _request(server, "GET", "/nope")[0] == 404
    # POST to an unknown route stays 404, not 405.
    assert _request(server, "POST", "/nope")[0] == 404

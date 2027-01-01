# Operating the SNAGLINE sidecar

A single runbook for running `snagline serve` in front of an agent you do not
control from Python: what to bind, how to authenticate, how to read health and
metrics, how to size it, and how to upgrade it.

The sidecar is a stdlib HTTP server with no runtime dependencies in its default
configuration. Two optional pieces are called out where they are needed: PyYAML
for a YAML security policy, and redis-py for the Redis lock backend. Where a knob
lives in `Config` and not on the command line, the environment variable is named.

## Deployment

Minimal start, bound to loopback:

```bash
snagline serve --host 127.0.0.1 --port 8787
```

It serves these routes:

| Route | Method | Purpose |
|:--|:--|:--|
| `/events` | POST | Ingest one `StepEvent` as JSON, answer 202. |
| `/hooks/claude-code` | POST | Ingest a native Claude Code hook payload, answer 202. |
| `/episodes/end` | POST | Close an episode id so it stops counting as active. |
| `/risks` | POST / GET | Record a risk; read the retained ones back. |
| `/security/eval` | POST | Evaluate a payload against `--policy`. |
| `/directive` | GET | The latest halt directive. |
| `/metrics` | GET | Prometheus exposition (or `?format=classic`). |
| `/health` | GET | Liveness, and the one route that is never auth-gated. |

`HEAD` is accepted wherever `GET` is and answers the same status and headers with
no body. A method a route does not accept, including a wrong `GET`, `HEAD` or
`POST`, answers 405 with an `Allow` header listing exactly the methods that route
accepts. Unknown routes answer 404. With a token configured, every route other
than `/health` checks the token before answering 404 or 405, so an unauthenticated
caller cannot probe which routes exist.

Run it under a supervisor that restarts it (systemd, a container restart
policy, launchd). The monitoring state is process-local: the risk buffer, the
metric counters, the detector state, the set of active episodes and the latest
halt directive. A restart loses all of it, whether or not a state backend is
configured, because the state backend shares episode locks and nothing else (see
[State backend](#state-backend)).

```ini
# /etc/systemd/system/snagline.service
[Unit]
Description=SNAGLINE sidecar
After=network-online.target

[Service]
EnvironmentFile=/etc/snagline/snagline.env
ExecStart=/opt/snagline/bin/snagline serve --host 127.0.0.1 --port 8787
Restart=always
RestartSec=2
User=snagline

[Install]
WantedBy=multi-user.target
```

Keep the token out of the unit file. A unit is normally world-readable, so
`Environment=SNAGLINE_SERVE_AUTH_TOKEN=<token>` publishes the secret to every
local user, and `systemctl show snagline` prints it back. `ExecStart` is worse:
`argv` is readable by every process on the host. Put the token in an
`EnvironmentFile` that only the service user can read, or in a systemd
credential:

```bash
install -m 0600 -o snagline -g snagline /dev/null /etc/snagline/snagline.env
printf 'SNAGLINE_SERVE_AUTH_TOKEN=%s\n' "$(cat /run/secrets/snagline-token)" \
  > /etc/snagline/snagline.env
```

Either way the process environment is readable by the service user and by root
through `/proc`, so the file mode and the service user are what keep the secret,
not the fact that it is an environment variable rather than an argument.

## Network and TLS

`--host` defaults to `127.0.0.1`, which is right when the agent runs on the same
machine. Bind a wider address only behind a firewall or a service mesh; the
sidecar does not implement rate limiting or IP allowlisting.

Plain HTTP is the default. For TLS, pass a PEM certificate and its key:

```bash
snagline serve --host 0.0.0.0 --port 8787 \
  --certfile /etc/snagline/server.pem --keyfile /etc/snagline/server.key
```

`--certfile` bundles the key when the file holds both, so `--keyfile` is
optional in that case. Add `--client-ca /etc/snagline/client-ca.pem` to require
mutual TLS: the sidecar then asks for a client certificate on every handshake
and rejects one that is missing or does not chain to that bundle.

Terminating TLS in a reverse proxy instead is supported and common: the
sidecar then speaks plain HTTP on loopback, and the proxy is the only listener.

## Auth tokens

One shared secret gates every route except `GET /health`:

```bash
snagline serve --auth-token "$(cat /run/secrets/snagline-token)"
```

Clients send it as `Authorization: Bearer <token>` or as `X-Snagline-Token:
<token>`. Prefer the environment variable `SNAGLINE_SERVE_AUTH_TOKEN` over the
flag, because the flag puts the secret in the process list:

```bash
SNAGLINE_SERVE_AUTH_TOKEN="$(cat /run/secrets/snagline-token)" snagline serve
```

With no token set, every route is open. That is only appropriate on a loopback
listener you control, and it is why `/health` is exempt: a supervisor has to be
able to probe the sidecar without holding the secret.

Rotating a token means restarting the sidecar; there is no dual-token window,
so rotate during a window where a brief 401 on ingest is acceptable, or put the
new token in place and restart all senders and the sidecar together.

## Policy configuration

`--policy` points at a JSON or YAML security policy used by
`POST /security/eval`:

```bash
snagline serve --policy /etc/snagline/policy.json
```

The flag has no environment fallback. `SNAGLINE_POLICY` is a different knob: it
sets `Config.policy`, the enforcement mode, one of `observe`, `callback` or
`halt_webhook`. Pointing it at a policy file does not configure
`/security/eval`, and it fails startup validation with
`policy must be one of 'observe', 'callback', 'halt_webhook'`.

JSON is the dependency-free choice. A YAML policy needs PyYAML, which is not
installed with the core package (`pip install pyyaml`, or the `dev` extra), and
`snagline serve --policy` exits at startup with a message saying so when it is
missing.

The halt policy is separate and lives on the escalation path. `--halt-forward
URL` enables it: every risk at or above `--min-severity-for-halt` (default
0.8) is POSTed to that URL, and the response
`{"action": "continue"|"pause", "reason": ...}` becomes the sidecar's latest
directive, readable by a host at `GET /directive`. `--halt-timeout` (default
0.25 seconds) bounds the round trip, and a timeout or an error fails open to
`continue`. Treat the halt endpoint as privileged: it can pause the agent.
`SNAGLINE_HALT_URL` and `SNAGLINE_MIN_SEVERITY_FOR_HALT` set the same values
from the environment, but `SNAGLINE_HALT_URL` on its own forwards nothing: halt
forwarding needs the enforcement mode as well, so set
`SNAGLINE_POLICY=halt_webhook` beside it. With the default mode the URL is
configured and unused.

Escalation sinks are chosen with `--sink`:

| Sink | Required flag |
|:--|:--|
| `console` (default) | none |
| `webhook` | `--webhook-url URL` |
| `slack` | `--slack-url URL` |
| `pagerduty` | `--pagerduty-key KEY` (`--pagerduty-source` labels the event, default `snagline`) |

`--min-severity info|warning|critical` drops risks below a threshold before
they reach the sink, and `--cooldown-seconds N` suppresses repeats of the same
key for N seconds (0, the default, disables it).

## Health and metrics

Liveness:

```bash
curl -fsS http://127.0.0.1:8787/health
```

Readiness for a supervisor is the same call: a 200 means the listener is
accepting and the handler is running. Because `/health` is not auth-gated, a
probe needs no token.

Metrics:

```bash
curl -fsS -H "Authorization: Bearer $SNAGLINE_SERVE_AUTH_TOKEN" \
  http://127.0.0.1:8787/metrics
```

`/metrics` is auth-gated like every other route. It renders Prometheus
exposition by default; `?format=classic` asks for the older format per request,
and `SNAGLINE_METRICS_FORMAT=classic` (or `Config.metrics_format`) changes the
default. An unrecognised value is logged and replaced by `prometheus`, so a
typo cannot silently change the scrape format.

The series to alert on:

- `snagline_events_total` flat while the agent is working: nothing is reaching
  the sidecar, which is a wiring problem, not a quiet agent.
- `snagline_risks_total{trigger,severity}` by trigger, to see which detector is
  carrying the noise.
- `snagline_episodes_active` climbing without `/episodes/end` calls: the host
  is not closing episodes, and the gauge will drift up. The gauge counts distinct
  ids seen since start, bounded at 10,000 entries with the least recently seen id
  evicted, so it plateaus rather than growing without limit; a second signal is
  needed once it reaches the cap. With `--episode-ttl-seconds` set it counts ids
  seen within the TTL instead, and an episode that is never closed drops out of it
  quietly, so the gauge alone no longer shows a missing `/episodes/end`.

### Pairing with a heartbeat

The sidecar's `/health` proves the listener is alive. It does not prove the
agent is still producing events, because a hung agent produces none. For that,
run the watch path with `--heartbeat` beside the sidecar and let an external
supervisor watch the file's mtime:

```bash
snagline watch --follow --file /var/log/agent/events.jsonl \
  --heartbeat /var/run/snagline/heartbeat
```

The file's mtime is touched on every ingest and on every idle follow-poll, so a
stale mtime means the watcher stopped polling, not that the agent stopped
producing events: a watcher that is still running keeps the mtime fresh while the
event file sits unchanged. Treat it as liveness for the watch process. To catch a
silent producer, alert on the event file's own mtime, or on
`snagline_events_total` not moving, rather than on the heartbeat. A cron entry, a
systemd timer or a Kubernetes probe can alert on a stale heartbeat file:

```bash
# /etc/cron.d/snagline-heartbeat
* * * * * test $(( $(date +%s) - $(stat -c %Y /var/run/snagline/heartbeat) )) -lt 120 || logger -t snagline "heartbeat stale"
```

For a host that posts to `POST /events` rather than writing a file, scrape
`snagline_events_total` on the same schedule and alert when it stops moving.

## Sizing and timeouts

| Knob | Default | What it bounds |
|:--|:--|:--|
| `--max-body-bytes` | 1000000 | POST body size; larger bodies get 413. Must be positive: `--max-body-bytes 0` exits at startup with status 2, because there is no unlimited value. |
| `--read-timeout` | 30 | Socket read timeout; a stalled sender is closed. Also `SNAGLINE_SERVER_READ_TIMEOUT` or `Config.server_read_timeout`. |
| `--episode-ttl-seconds` | disabled | Expiry for episode ids not seen for this long; 0 disables it. Also `SNAGLINE_EPISODE_TTL_SECONDS` or `Config.episode_ttl_seconds`. |
| `--max-risks` | 1000 | How many risks are retained for `GET /risks`. |

The sidecar is a single stdlib `ThreadingHTTPServer` with one thread per
connection and no cap on concurrent connections, so a slow or stalled client
holds a thread and a socket for as long as it stays connected. Size it for the
concurrency you expect as well as for the request rate: threads and their stacks,
open sockets, and the `--read-timeout` that eventually reclaims a stalled one.
Raise `--max-body-bytes` only when a payload is actually being turned away with
413.

Episode TTL is worth setting on a long-lived sidecar. Without it,
`snagline_episodes_active` only falls when a host calls `/episodes/end`, and a
host that crashes mid-episode leaves its ids counted forever. Note the TTL is a
wall-clock value with monotonic expiry, so replayed traffic can resurrect a
stale id.

### State backend

`SNAGLINE_STATE_BACKEND` (`memory` or `redis`, default `memory`) picks where
per-episode locks live; `SNAGLINE_STATE_REDIS_URL` and
`SNAGLINE_STATE_REDIS_LOCK_TIMEOUT` configure the Redis one. These three are read
by `snagline.state`, not by `Config`, so they do not appear in `snagline serve
--help`; set them in the service environment.

Redis coordinates episode locks across processes. It does not persist or share
the risks, the metrics, the detector state, the active episodes or the last
directive: those stay in each process, so a restart still loses them, and two
workers handling one episode keep separate histories for it. Use it to stop two
processes from working the same episode at once, not to keep state alive across
a restart.

redis-py is an optional dependency (`pip install redis`; there is no
`snagline[redis]` extra). With the client missing, or with
`SNAGLINE_STATE_REDIS_URL` unset or unparseable, the backend logs a warning and
falls back to in-memory locks, so check the startup log rather than assuming the
Redis backend is in use.

## Log format

`SNAGLINE_LOG_FORMAT=json` adds a `LoggingSink` beside the default console sink,
so every risk that reaches the console is also written as one JSON record. It
does not convert the sidecar's other log lines: the startup banner, request
warnings and tracebacks stay as they are. It is also only wired into the default
console sink pair, so an explicit `--sink webhook`, `slack` or `pagerduty` does
not get the JSON record. For a pipeline that needs JSON only, ship the console
output as it is and read risks from the webhook sink instead. Leave the knob
unset for human-readable lines.

## Upgrade and rollback

Releases are tagged and the changelog is assembled from fragments under
`changelog.d/` into `CHANGELOG.md`; CI runs a version-tag check, so the tag and
`pyproject.toml` agree in every release. Upgrading is:

```bash
pip install --upgrade snagline
snagline --version
```

The `dev` extra is for working on SNAGLINE, not for running it: it installs
pytest, pytest-cov, ruff, mypy and PyYAML into the same environment. Install it
only where you are running the test suite or linting, and install PyYAML on its
own if a YAML policy is the only thing you need from that list.

Before upgrading a production sidecar, check the release notes for changes to
the route surface, the metric names, and the config keys. The metric names are
a scrape contract: renaming a series breaks dashboards and alerts silently, so
a rename lands with a note in the changelog rather than as a surprise.

Rolling back is a reinstall of the previous version and a restart; there is no
on-disk migration to undo. Nothing the sidecar writes outlives the process except
the Redis episode locks, which expire on their own and are re-created by
whichever process takes the episode next.

## See also

- [README](../README.md) for the quick start and the configuration table.
- [docs/FRAMEWORK_BRIDGES.md](FRAMEWORK_BRIDGES.md) for the bridge payloads.
- [docs/ADAPTER_GUIDE.md](ADAPTER_GUIDE.md) and
  [docs/DETECTOR_GUIDE.md](DETECTOR_GUIDE.md) for the contracts behind the
  detectors.
- [docs/MCP_GATEWAY.md](MCP_GATEWAY.md) for the MCP surface.

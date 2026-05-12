# CCH Responses SSE Shim

Small reverse proxy for Claude Code Hub (CCH) deployments that route Codex
`/v1/responses` traffic to Sub2API.

The shim only reshapes successful Responses SSE streams:

- normal requests and non-SSE responses are passed through unchanged
- `response.completed` / `response.done` is held until the upstream stream
  reaches EOF, then flushed to the client
- failed, incomplete, and cancelled terminal events are not converted to success

This is intended for CCH clients that can mark a request as aborted when the
terminal SSE event arrives before the proxy observes upstream EOF.

## Docker Compose

From the `deploy/` directory:

```bash
docker compose -f docker-compose.local.yml -f docker-compose.cch-sse-shim.yml up -d --build cch-sse-shim
```

The service publishes port `18081` by default and forwards to
`http://sub2api:8080` inside the compose network.

Configure the CCH provider base URL to the host port exposed by the shim, for
example:

```text
http://<host-ip>:18081/v1
```

Useful environment variables:

```env
SHIM_PORT=18081
SHIM_BIND_HOST=0.0.0.0
SHIM_UPSTREAM_BASE_URL=http://sub2api:8080
SHIM_TERMINAL_EOF_TIMEOUT_MS=5000
SHIM_HELD_TRAILER_MAX_BYTES=2097152
```

Rollback by pointing the CCH provider URL back to the normal Sub2API port, or
stop the shim:

```bash
docker compose -f docker-compose.local.yml -f docker-compose.cch-sse-shim.yml stop cch-sse-shim
```

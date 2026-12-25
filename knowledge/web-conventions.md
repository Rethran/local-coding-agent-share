# Web conventions (FastAPI) for manual control

## Shape
- `create_app(manual, token, start_expiry=True) -> FastAPI` in `api.py`. No module-level `app`, no globals; keep dependencies on `app.state`.
- Routes live under `/api/...`; the single page is served at `/`. Route handlers are plain `def` (FastAPI runs them in a thread pool), because the heat pump client blocks.
- Request and response bodies are pydantic models in `api_models.py` (`ConfigDict(extra="forbid")` for requests).
- Authentication: dependency `require_auth` checks `Authorization: Bearer <ECODAN_API_TOKEN>` with `hmac.compare_digest`. `/api/health` and `/` need no token.

## Routes
| Method | Path | Body | Result |
|---|---|---|---|
| GET | /api/health | none | `{status, version}` |
| GET | /api/status | none | state (temperatures), switches, release_at, dry_run |
| POST | /api/commands/heating | `{on, minutes?}` | switches after the command |
| POST | /api/commands/hot-water | `{on, minutes?}` | switches after the command |
| POST | /api/commands/boost | none | switches |
| POST | /api/commands/release | none | switches (everything back to normal) |
| GET | /api/commands?limit= | none | recent command records |

## Errors
- Handlers return `{"error": {"code", "message", "context", "hint"}}`. Status: AuthError 401, UsageError and validation 400, HeatPumpError and PriceSourceError 502, AlreadyRunningError 409, other EcodanError 500, unexpected 500 (`E-INTERNAL`, no traceback in the body).

## Safety
- Listens on 127.0.0.1 unless `--allow-remote`. Commands are serialised by a lock. OFF commands are timed (default 120, max 480 minutes) and auto-release. On shutdown the app releases the heat pump.
- The token is never logged, echoed or stored in the browser (JavaScript variable only). The page has no external resources.

## Tests
- `TestClient(create_app(ManualControl(FakeHeatPump(), CommandLog(), now), "t" * 20, start_expiry=False))`.
- Check status codes, JSON error codes, and the `calls` of the fake. Never contact a real device.

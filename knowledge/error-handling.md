# Error handling rules

Goal: when something goes wrong at runtime the cause is easy to find, in one place, without guessing.

## Error types (errors.py)
`EcodanError(message, context=..., hint=...)` with a `code`. Text form: `[CODE] message (key=value, ...) | hint: ...`.
| Class | Code | Typical cause | Exit code |
|---|---|---|---|
| UsageError | E-USAGE | wrong command line or request | 2 |
| AuthError | E-AUTH | missing or wrong API token | 2 |
| ConfigError | E-CONFIG | bad config file, missing environment variable | 2 |
| PriceDataError | E-PRICE-DATA | bad price row or XML | 4 |
| PriceSourceError | E-PRICE-SOURCE | ENTSO-E unreachable or HTTP error | 4 |
| HeatPumpError | E-HEATPUMP | ESP32 unreachable, bad status, bad credentials | 4 |
| StateFileError | E-STATE | state file unreadable or unwritable | 4 |
| AlreadyRunningError | E-LOCKED | another instance holds the lock | 3 |
| InternalError / anything else | E-INTERNAL | a bug | 70 |
| EcodanError (generic base) | E-ERROR | only used when no specific class fits | 70 |
Interrupted by the user: 130.

## Rules
- Only EcodanError subclasses are raised (plus KeyboardInterrupt, SystemExit, NotImplementedError).
- Wrap low-level errors at the boundary with `translate_errors(...)` or `raise X(...) from exc`; never `from None`.
- Context carries facts (operation, path, url without secrets, status, attempts), never secrets. Secrets are redacted automatically
  (keys containing token, password, secret, authorization; `redact_url`; `SecretRedactingFilter`).
- Fail-safe paths (state, cache, price file, price source, sensors) return an empty or default value AND log one WARNING
  with the error text. Silence is a bug.
- Broad `except Exception` exists only in runner.py, loop.py, cli.py and crash.py, with `# noqa: BLE001` and a reason, and always logs with traceback.
- Every module logs with `logger = logging.getLogger(__name__)`. Log format: `%(asctime)s %(levelname)s %(name)s [%(tick_id)s] %(message)s`.
- Every tick runs inside `tick_scope(tick_id)`, so all its log lines share an id.

## Boundary behaviour (cli.run_cli)
- EcodanError: one friendly line on stderr (`error: [CODE] message | hint: ...`), logged, exit code from `exit_code_for`.
- Unexpected exception: CRITICAL log with traceback, crash report file (traceback, cause chain, recent log lines, versions, redacted argv), exit 70.
- `--debug`: DEBUG log level and traceback on stderr. `--diagnose`: JSON diagnostics without secrets. `--health`: heartbeat check.
- Uncaught exceptions in threads and at top level are routed to the same crash report writer.
- Startup checks (`validate_startup`) reject bad options before any work starts.

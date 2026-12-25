# Clean code rules for this project

## Layers (dependency rule: arrows point inward only)
- core: prices, config, reasons, errors, redact, exit_codes, log_context, commandlog, api_auth, decision, context, policies, apply, ports, client, logline, tariff, retry, history
- adapters: esphome, http_adapters, entsoe, price_cache, price_source, store, lock, fsutil, heartbeat, dryrun, logging_setup, pause, manual_mode, env_settings, crash
- app: manual, runner, app_config, diagnostics, startup_checks, runtime, loop, cli, __main__
- web: api, api_models, web_server (the only modules that may import fastapi, pydantic or uvicorn)
Core imports only the standard library and core. Adapters may import core. App may import anything.
Only `__main__` imports `cli`. Concrete classes are created only in `runtime.build_runtime`.

## Principles and how they show up here
- Single responsibility: one reason to change per function and module; `run_once` only orchestrates.
- Open/closed: new behaviour = new policy function or new entry in `MODE_ACTIONS`, not an edit of `run_once`.
- Liskov: any object with the right methods works (FakeHeatPump, DryRunClient, EsphomeClient).
- Interface segregation: depend on `StateReader` or `HeatPumpActuator`, not on everything.
- Dependency inversion: runner and apply depend on ports (Protocols), adapters implement them.
- DRY: no duplicated logic; shared behaviour lives in one private helper.

## Limits (enforced by tests)
- function at most 25 lines, at most 4 parameters, nesting at most 3
- no magic numbers in function bodies (0, 1, -1, 2 allowed): use UPPER_CASE module constants
- names say what they mean; no abbreviations that need a comment
- docstring on every module and public function; no comments that repeat code
- no `print` outside cli.py; no silent `except`; no secrets in logs
- no test doubles, mocks or placeholder strings in src/

## Refactoring method
Keep all tests green. Make one small change, run the tests, repeat. Do not change behaviour while refactoring.

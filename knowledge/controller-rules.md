# Controller rules (single source of truth)

Goal: shift heat pump load away from expensive electricity slots using only software (no relays).

## Modules (src/ecodan_ctl/)
core: prices, config, reasons, errors, redact, exit_codes, log_context, commandlog, api_auth, decision, context, policies, apply, ports, client, logline, tariff, retry, history
adapters: esphome, http_adapters, entsoe, price_cache, price_source, store, lock, fsutil, heartbeat, dryrun, logging_setup, pause, manual_mode, env_settings, crash
app: manual, runner, app_config, diagnostics, startup_checks, runtime, loop, cli, __main__
web (FastAPI, pydantic, uvicorn allowed): api, api_models, web_server (+ static/index.html)
Test doubles live in tests/fakes.py and tests/sim.py only, never in src.

## Decision pipeline order (runner.run_once)
decide -> min hold -> max block -> indoor safety -> outdoor safety -> (pause policy) -> apply

## Invariants
- Any doubt means Mode.NORMAL: missing prices, stale prices, unknown indoor or outdoor temperature, any error, pause flag.
- BLOCK is never allowed when indoor temperature is unknown or below config.min_indoor_c.
- BLOCK is never allowed when outdoor temperature is unknown or below config.min_outdoor_block_c.
- BLOCK never lasts longer than config.max_block_minutes.
- Mode changes are held for config.min_hold_minutes (compressor protection).
- The controller talks to the heat pump only when the mode changed or config.reassert_minutes passed (needs_apply). force_dhw is sent only when entering BOOST.
- run_once never raises. On error it calls release_all(client) and returns Decision(NORMAL, "error"). Failures are counted; a CRITICAL log line is written at config.failure_alert_threshold.
- When the program stops (also on SIGTERM) release_all is called.
- All times are timezone-aware datetimes passed in by the caller. Each PricePoint has its own `minutes`.
- Prices are in c/kWh. The tariff decorator adds margin and day/night transfer fees before ranking.
- Files (state, cache, heartbeat) are written atomically. State and cache problems mean "start fresh" plus ONE warning with the error code, never a crash and never silence.
- Manual commands (API/UI) go through ManualControl only; timed OFF commands auto-release; manual mode makes the automation skip its ticks.
- Errors: see the error-handling knowledge pack. Only EcodanError subclasses are raised; every one has a code, message, context and hint.

## Defaults
block_fraction 0.25, boost_fraction 0.15, min_hold_minutes 60, max_block_minutes 180,
min_indoor_c 19.0, min_outdoor_block_c -20.0, dhw_target_c 50.0, reassert_minutes 10,
failure_alert_threshold 5, block_dhw/block_heating/boost_dhw all true

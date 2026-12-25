# Operations and security

## Secrets
- ENTSOE_TOKEN: ENTSO-E API token. ECODAN_ESP_USER / ECODAN_ESP_PASSWORD: ESPHome web server login.
- Secrets come only from environment variables (passed as a mapping parameter), never from command-line options,
  config files, logs, error messages or the repository. .gitignore keeps state, caches, logs and .env out of git.

## ESP32 hardening (human task, documented in docs/ESP32-SETUP.md)
- Enable web_server auth, an OTA password and API encryption; keep the device off exposed networks.
- Watchdog on the ESP32: release the prohibit switches itself after about 60 minutes without a command.

## Runtime files
- state file (JSON, atomic writes), price cache (JSON), heartbeat (JSON), history (JSONL), pause flag (empty file),
  lock file (single instance), crash reports (folder, last 10 kept). Exit codes: 0 ok, 1 problems found, 2 usage or config error, 3 already running, 4 external system error (heat pump, prices, state file), 70 internal error, 130 interrupted.

## Rollout
Shadow mode (--dry-run) first, then hot water only, then heating, then boost. Roll back with --release and --pause.

# Ecodan via ESPHome web server (CN105 interface)

The ESP32 on the heat pump's CN105 port runs ESPHome and exposes a small HTTP API on the LAN.

## Assumed endpoints (verify on the real device before the first live run)
- `POST {base}/switch/{name}/turn_on` and `/turn_off`
- `POST {base}/button/{name}/press`
- `GET  {base}/sensor/{name}` returns JSON like `{"id": "sensor-x", "state": "48.5 \u00b0C", "value": 48.5}`

Entity names are URL-quoted. The names in `EntityNames` are placeholders taken from dashboard labels;
the real names must be confirmed on the device and edited in one place (the EntityNames defaults or the config file).
When the web server has a password, send HTTP Basic auth: header `Authorization: Basic base64(user:password)`.

## Behaviour mapping
- BLOCK: server control on, prohibit DHW (if config.block_dhw), prohibit heating (if config.block_heating).
- BOOST: server control on, prohibits off, force DHW once when entering BOOST.
- NORMAL: prohibits off, then server control off.

## Test rule
All HTTP functions and sleep are injected (`http_post(url, headers) -> int`, `http_get(url, headers) -> (int, dict)`).
Tests use lambdas or FakeHeatPump and never touch the network or really sleep.

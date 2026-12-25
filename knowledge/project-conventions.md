# Project conventions (read this first)

## How to read a task file
- `# ECODAN-NNN: title` is the only task you work on. `Depends on` tasks are already done.
- `Files:` lists the only files you may create or change. Everything else stays untouched.
- `## Requirement` is the exact behaviour. `## Tests` lists test names: write these tests first, watch them fail, then implement.
- `## Out of scope` says what NOT to do. `## Verify` is the command to run before you finish. `## Done when` is the checklist.
- A phrase like "a later task does X" means: do not do X now.

## Layout
- Source: `src/ecodan_ctl/<module>.py`; tests: `tests/test_<module>.py`; docs: `docs/`; static page: `src/ecodan_ctl/static/index.html`.
- One responsibility per module. Layers: core, adapters, app, web (see clean-code-rules). Imports only point inward.

## Style
- Python 3.11, type hints everywhere, frozen dataclasses for data, `from __future__ import annotations` is not needed.
- Names: modules and functions `snake_case`, classes `PascalCase`, constants `UPPER_CASE`, private helpers `_leading_underscore`.
- Time is passed in (`now`), never read inside logic. No global mutable state. No `print` outside cli.py.
- Raise only the project errors from `errors.py`, always with a clear message, context and hint (see error-handling).
- Log with `logger = logging.getLogger(__name__)`; never log secrets.

## Tests
- pytest, one assertion idea per test, test names exactly as listed in the task. Use `tmp_path` for files and `caplog` for logs.
- Tests never use the network, the real clock, the real environment or real sleeping. Inject fakes (`FakeHeatPump`, lambdas).
- Web tests use `fastapi.testclient.TestClient`.
- Run the Verify command; fix failures before finishing. Never delete or weaken an existing test to make it pass.

## Dependencies
- Standard library only, except the web modules (FastAPI, pydantic, uvicorn) and `tzdata` on Windows. Test extras: pytest, httpx.

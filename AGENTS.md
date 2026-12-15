# Blacki Architecture and Development Guide

## Philosophy

**Blacki** (also called BlackKey) is a Telegram-first personal assistant built on
Google ADK and designed to run on inexpensive self-hosted infrastructure. The
guiding principle is to keep the agent lightweight and delegate expensive work
to managed services.

### Self-Hosted Agent, Managed Tools

The agent itself runs on a $5-10/month VPS. Expensive or stateful tools should
use a managed service or an isolated sandbox whenever possible:

- **Browser automation** → `agent-browser` inside the session OpenSandbox
  (not host Chromium, local Playwright, or Puppeteer)
- **Search** → Brave Search API (not self-hosted SearXNG)
- **LLM** → OpenAI Responses API with native Gemini fallback (not self-hosted Ollama)

This architecture keeps the agent host footprint minimal. Managed services
handle maintenance, scaling, updates, and geographic distribution; the
OpenSandbox handles code execution and browser isolation.

### Browser boundary

The root agent calls `agent_browser(args)`, which runs the pinned
`agent-browser` CLI in the current session's OpenSandbox. Chromium, its profile,
cookies, and screenshots stay in that temporary sandbox; the Blacki host runs no
browser and stores no browser profile. The sandbox image must provide
`agent-browser`, Chromium, and the bundled `agent-browser` usage guides. Size
the sandbox memory and CPU for Chromium, and treat every page as untrusted
input. Do not add a host-side browser or copy browser state onto the Blacki host.

### Why This Matters

Self-hosting everything sounds appealing, but for a personal assistant:
- Browser automation needs headless Chromium; Blacki runs it in the sandbox
  rather than on the agent host
- Search indices need constant crawling and updates
- LLM inference needs GPU or is painfully slow

By delegating to managed services and isolating Chromium in the sandbox, the
agent host stays fast, cheap, and reliable. The server can be a tiny VPS that
costs less than a coffee per month.

### Tool Design Principles

1. **Cloud-first**: Default to managed service APIs
2. **Minimal dependencies**: The server should run on minimal resources
3. **Graceful degradation**: Tools should fail gracefully if API keys are missing
4. **Stateless where possible**: Let managed services handle state

## Architecture

Blacki has a small host-side control plane and several separately authorized
capability boundaries:

- `src/blacki/server.py` starts the FastAPI and ADK runtime, health endpoints,
  storage, and optional Telegram polling.
- `src/blacki/agent.py` builds the root agent, model configuration, plugins, and
  the public and private Telegram agent variants.
- `src/blacki/container.py` owns the process-wide lazy SQLite storage container.
- `src/blacki/runtime/registry.py` is the tool factory. It decides which tools
  are exposed for the public runner and the Telegram root agent.
- `src/blacki/runtime/prompts.py` contains root instruction text and
  `TemporalContextPlugin`. Feature-specific operating and safety instructions
  belong in a loaded skill when possible.
- `src/blacki/surfaces/telegram/` maps private Telegram chats and topics to ADK
  sessions. Telegram long polling is outbound and does not require a public
  webhook.
- SQLite stores application data, session metadata, OAuth state, and catalogs.
  Secrets and refresh tokens stay on the Blacki host and are never copied into
  a sandbox.

The root agent may receive private, user-scoped integrations such as Google
Health, Gmail, TTS, and durable user files. Public ADK requests receive
only the tools explicitly allowed for their boundary.
Shared session-sandbox access does not grant access to another user's accounts.

### File lifecycle and storage boundaries

The sandbox and Cloudflare R2 solve different problems:

- The OpenSandbox instance is session-scoped, created lazily, and temporary.
  Its default lifetime is currently 30 minutes. It is the working area for
  inspection, parsing, code execution, and intermediate results.
- Cloudflare R2 is optional durable storage for supported Telegram attachments.
  When `R2_FILES_ENABLED=true` and the private bucket is configured, Blacki
  writes the attachment to R2 and records owner-scoped metadata in SQLite.
- A supported Telegram upload may therefore have both an R2 object and a
  sandbox working copy. The copies are independent. If R2 fails, processing
  may continue with a temporary sandbox copy and a warning. If the sandbox is
  unavailable after R2 succeeds, the durable object can be restored later.
- `list_user_files` lists the owner's R2 catalog, `restore_user_file` copies an
  R2 object into the current sandbox, and `delete_user_file` removes an exact
  owner-scoped durable object after confirmation.
- Gmail attachment downloads currently write only to the current session
  sandbox. They do not automatically go to R2, do not enter the durable file
  catalog, and are not sent through Telegram automatically. The Gmail result
  files used to keep large email bodies out of model context follow the same
  temporary sandbox boundary.

Treat every sandbox file as untrusted input. Do not execute, extract, or open
downloaded attachments automatically. R2 credentials and other provider
credentials must remain outside the sandbox. Any future feature that moves a
file from a sandbox to R2 must explicitly define ownership, retention, naming,
deduplication, failure cleanup, and user-facing consent.

### Gmail boundary

Gmail is a direct Gmail REST API connector under `src/blacki/features/gmail/`,
not a general-purpose shared service. OAuth credentials are stored per private
Telegram user, Gmail tools are registered only for the private root-agent
flow; public agents cannot call Gmail. The Gmail skill in
`src/blacki/skills/gmail/SKILL.md` supplies the agent-facing usage and safety
rules; loading the skill is not itself an authorization grant.

### Production observability

Start production incident investigations in [OpenObserve](http://100.77.130.71:5080/)
over Tailscale. The operator's `~/.zshrc` provides `OO_USER` and `OO_PASS`.
Load them in a login shell and pass them through the environment to an HTTP
client using Basic authentication. Keep credential values out of command
arguments, output, and repository files.

- In the UI, select organization `default` and stream `default`. In Logs,
  filter on `service_name = 'blacki'`. Use the incident's timezone when
  setting the time range, then widen the range backward to find the first
  error and forward through recovery.
- For read-only API queries, `GET /api/default/streams?type=logs` lists log
  streams and `POST /api/default/_search?type=logs` searches a stream. Supply
  `query.sql`, `query.start_time`, `query.end_time`, and `query.size` in the
  request body. The API takes Unix timestamps in microseconds. Use
  `type=traces` for trace queries. [OpenObserve Search API](https://openobserve.ai/docs/reference/api/search/search/)
- In a Telegram incident, check for polling errors, `Telegram access control
  failed closed`, voice transcription errors, and `Message turn superseded`.
  Blacki retries polling failures with backoff and honors Telegram's retry
  delay. HTTP 401 and 403 from Telegram stop polling. Use `Telegram
  polling still failing` to detect a prolonged retry streak. `Telegram polling
  recovered` marks the first successful poll, including an empty result.
  Compare `service_instance_id` to tell whether recovery followed a restart.
  Verify an end-to-end reply with `Sent ADK response` and use `trace_id` where
  present to find the associated trace. `/ready` checks SQLite connectivity, so
  a healthy check can coexist with stopped Telegram polling.
- Log bodies, exception details, and model spans can contain private data and
  credentials. Select only the fields needed and redact sensitive values before
  sharing excerpts. If remote telemetry is missing, check Compose stdout and
  the host's `./logs/blacki-telemetry.log` and `./logs/blacki-traces.log`.

Run this SQL in the `default` Logs stream with the incident time range selected
to trace polling failures and recovery.

```sql
SELECT _timestamp, severity, service_instance_id, body, exception_type
FROM "default"
WHERE service_name = 'blacki'
  AND instrumentation_library_name = 'blacki.telegram.bot'
  AND (
    body LIKE '%stopping polling%'
    OR body LIKE 'Telegram polling failed%'
    OR body LIKE 'Transient Telegram API error in polling loop%'
    OR body LIKE 'Telegram API error in polling loop%'
    OR body LIKE 'Telegram transport error in polling loop%'
    OR body LIKE 'Telegram polling still failing%'
    OR body LIKE 'Telegram polling recovered%'
    OR body LIKE 'Error in polling loop%'
    OR body LIKE 'Telegram bot stopped%'
    OR body LIKE 'Starting Telegram bot polling%'
    OR body LIKE 'Sent ADK response%'
  )
ORDER BY _timestamp ASC
```

See [Observability](docs/base-infra/observability.md) for exporters, local files,
and retention.

## Project Overview

Blacki is a production-ready personal assistant built with the Google Agent
Development Kit (ADK) on self-hosted infrastructure. It provides a clean,
observable foundation that can run on bare metal, a VPS, or a private cloud.

### Key Technologies
*   **Language:** Python 3.13+
*   **Framework:** Google ADK (`google-adk`)
*   **Model Interface:** OpenAI Responses API with native Google ADK Gemini fallback
*   **Server:** FastAPI
*   **Database:** PostgreSQL (via `asyncpg`)
*   **Observability:** OpenTelemetry (OTel) with local JSON trace files
*   **Infrastructure:** Docker, Docker Compose

## Building and Running

### Prerequisites
*   Python 3.13+
*   [`uv`](https://github.com/astral-sh/uv) (Package Manager)
*   Docker & Docker Compose (for containerized deployment)

### Setup
1.  **Configure Environment:**
    Copy `.env.example` to `.env` and set the required variables:
    *   `AGENT_NAME`: Unique ID for the agent.
    *   `DATABASE_URL`: Postgres connection string.
    *   `OPENAI_API_KEY` / `GOOGLE_API_KEY`: LLM API keys.

2.  **Install Dependencies:**
    ```bash
    uv sync
    ```

### Execution Commands

| Task | Command | Description |
| :--- | :--- | :--- |
| **Run Locally** | `uv run python -m blacki.server` | Starts the agent server on localhost:8080. |
| **Run (Script)**| `uv run server` | Alternative command using the project script entry point. |
| **Docker Run** | `docker compose up --build -d` | Builds and starts the agent in a Docker container. |
| **Test** | `uv run pytest` | Runs the test suite. |
| **Lint** | `uv run ruff check` | Runs linter checks. |
| **Format** | `uv run ruff format` | Formats code using Ruff. |
| **Type Check** | `uv run mypy .` | Runs static type checking. |

## Development Conventions

### Required cross-feature impact review

Before implementing or materially changing a feature, inspect the existing
features and data paths that it may touch. The implementation agent must
actively consider at least:

- user identity and authorization boundaries;
- Telegram and ADK session behavior;
- sandbox lifetime and whether a file is temporary or durable;
- Cloudflare R2 storage, catalog, retention, restore, and deletion behavior;
- OAuth scopes, token ownership, external APIs, and privacy implications;
- model context size, logs, traces, and whether content can leak across users;
- confirmation requirements for state-changing operations; and
- failure and partial-success behavior when one storage or provider is down.

Do not assume that a new file-producing feature should use the same lifecycle
as Telegram uploads. If the request does not specify whether a new artifact is
sandbox-only, copied to R2, sent to Telegram, or retained elsewhere, complete
the read-only investigation first and ask the user one focused question before
choosing a persistence or delivery policy. Explain the current behavior and
the available options so the user can decide. If the user has already decided,
state that assumption in the implementation summary and verify every affected
boundary.

For every new integration, identify which existing agents and toolsets should
see it, whether it should be skill-gated, and how it interacts with existing
storage and privacy controls. Do not broaden a feature's data retention or
external delivery merely because another feature already does so.

### Code Structure
*   **`src/blacki/`**: Organized into six top-level packages plus thin entrypoints.
    *   `agent.py`: Thin ADK composition and discovery entry point.
    *   `container.py`: Process-wide DI container for lazy SQLite storage singletons.
    *   `server.py`: FastAPI server entry point with OTel instrumentation.
    *   `core/`: Shared primitives (config, paths, crypto, identity, time, validation, storage base, observability setup & ledger).
    *   `models/`: Model catalog, factory, inference profiles, cost accounting, and `openai/` Responses API adapter.
    *   `runtime/`: ADK runner (`adk.py`), lifecycle callbacks (`lifecycle.py`), root prompts (`prompts.py`), tool registry (`registry.py`), skill loader (`skills.py`), and action identity.
    *   `features/`: Self-contained vertical capabilities (`browser_takeover`, `declarative_db`, `gmail`, `health`, `meals`, `reminders`, `sandbox`, `search`, `speech`, `user_files`, `weather`, `wiki`, `workouts`), each colocating its storage, service, tools, and plugins.
    *   `surfaces/`: User and operator interfaces (`dashboard`, `miniapp`, `telegram`).
    *   `skills/`: Bundled `SKILL.md` markdown assets.

*   **`tests/`**: Unit and integration tests.

### Code Quality
Before committing anything or creating a Pull Request, you **must** ensure all local checks pass. This includes running formatting, linting, type checks, and tests. The CI pipeline will run these same checks and fail if they are not satisfied:

1.  **Format Code:** `uv run ruff format`
2.  **Lint Code:** `uv run ruff check`
3.  **Type Check:** `uv run mypy .`
4.  **Run Tests:** `uv run pytest --cov=src`

**⚠️ CRITICAL WARNING:** If you modify code to fix an error reported by one of these tools (e.g., adding type hints for `mypy` or `# noqa` comments for `ruff check`), you **MUST** re-run the entire suite of checks starting from `ruff format`. Fixing an error for one tool frequently breaks the rules of another (especially formatting). Do not commit until all checks pass consecutively without any further file modifications.

Ensure all steps pass locally before staging and committing files to avoid CI failures.

### Testing Standards for AI Assistants
When asked to write or modify tests, you **MUST** adhere to the following strict guidelines derived from the ADK philosophy:

1.  **Real Code Over Mocks**:
    *   **Do not mock** internal logic (e.g., `LlmAgent`, `Prompt`, `Tool`). Use the real classes.
    *   **Only mock** external boundaries (e.g., `OpenAI SDK`, `asyncpg`, `Network APIs`).
    *   **Why?** This ensures we test the integration of components, not just isolated units.

2.  **Pytest Best Practices**:
    *   Use **fixtures** (`conftest.py`) for setup/teardown.
    *   Use **`@pytest.mark.parametrize`** for testing multiple inputs/outputs.
    *   Use **`tmp_path` fixture** for any file system operations.
    *   **Strict Mocking**: Always use `create_autospec(spec_set=True)` to ensure mocks match the actual API.

3.  **Test Coverage**:
    *   Every new feature **must** have a corresponding test.
    *   Tests must cover both the "Happy Path" (success) and "Edge Cases" (failure/errors).

### Deployment
*   **Containerization:** The `Dockerfile` provides a multi-stage build optimized for production.
*   **CI/CD:** GitHub Actions workflows (`.github/workflows/`) handle testing, linting, and publishing Docker images to GHCR.

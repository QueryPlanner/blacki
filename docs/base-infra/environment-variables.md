# Configuration

Copy `.env.minimal` for the Telegram golden path or `.env.example` for all
documented options. Keep `.env` private.

## Required values

**`AGENT_NAME`**

:   Required unique service identifier. Compose fails during interpolation when
    it is absent.

**One model API key**

:   Set `OPENAI_API_KEY` or `GOOGLE_API_KEY`. Startup validation fails when
    both are absent.

An explicit `ROOT_AGENT_MODEL` is strongly recommended. When it is unset, Blacki
uses `gpt-6-luna` if `OPENAI_API_KEY` is set and `gemini-2.5-flash` otherwise.

## Docker Compose host settings

These values are consumed by Compose rather than `ServerEnv`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `HOST_BIND_IP` | `127.0.0.1` | Production host interface for the published port |
| `HOST_PORT` | `8080` | Host-side port |
| `RESTART_POLICY` | `unless-stopped` | Compose restart policy |
| `IMAGE` | `blacki:local` | Image name or verified registry reference |
| `ENV_FILE` | `.env` | File injected into the container |

`HOST` and `PORT` are different: they control the process inside the container.
Compose sets them to `0.0.0.0` and `8080`; the supported overlays publish only
to host loopback by default. The production overlay uses `HOST_BIND_IP` when it
is explicitly set, and `HOST_PORT` selects the host-side port. Set
`HOST_BIND_IP` to the server's Tailscale IPv4 address for direct tailnet access
to `/dashboard`. Do not set it to `0.0.0.0`; that publishes the private-data
surface on every host interface.

## Server

| Variable | Default | Purpose |
| --- | --- | --- |
| `AGENT_NAME` | None | Required identity for the service and telemetry |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL` |
| `HOST` | `127.0.0.1` | Process bind address outside Compose |
| `PORT` | `8080` | Process port outside Compose |
| `AGENT_DIR` | `src` | ADK agents and local-state base directory |
| `SERVE_WEB_INTERFACE` | `false` | Enable the ADK development web interface |
| `RELOAD_AGENTS` | `false` | Reload agent definitions; development only |
| `ALLOW_ORIGINS` | local origins JSON | JSON array of CORS origins |
| `AGENT_ENGINE` | unset | Optional Agent Engine identifier |
| `SQLITE_PATH` | `{AGENT_DIR}/.adk/tools.db` | SQLite file for application tools |
| `BLACKI_COST_LEDGER_PATH` | `{AGENT_DIR}/.adk/costs.db` | Content-free model usage and cost ledger |

For `ALLOW_ORIGINS`, use a JSON array string:

```dotenv
ALLOW_ORIGINS=["http://127.0.0.1","http://127.0.0.1:8080"]
```

## Model providers

=== "OpenAI"

    ```dotenv
    ROOT_AGENT_MODEL=gpt-6-luna
    OPENAI_API_KEY=replace-me
    ```

    **Workload identity** can replace both API keys. Configure an
    [OIDC provider](https://developers.openai.com/api/docs/guides/workload-identity-federation/)
    with an exact issuer, audience and subject. Map it to a project service
    account restricted to Responses write access. Set the repository variables
    `OPENAI_IDENTITY_PROVIDER_ID` and `OPENAI_SERVICE_ACCOUNT_ID` to its IDs.
    Either variable suppresses both key values during deployment. Partial
    configuration stops startup. Remove admin keys and custom OpenAI headers.

    The host must refresh a signed JWT in
    `~/.local/share/blacki-oidc/issued/token` before expiry. Keep any signing key
    outside that directory and outside the checkout. Use owner-only permissions
    with UID 1000. For example, publish a five-minute assertion every minute
    by renaming a completed private file into place. Only the issued directory
    is mounted read-only. For manual Compose deployments set `OPENAI_OIDC_SOURCE`
    to its absolute path. Outside Compose, set `OPENAI_SUBJECT_TOKEN_FILE`
    to the projected JWT path (default `/run/blacki-oidc/token`).

    The SDK caches short-lived OpenAI access in memory. It rereads the JWT on
    renewal. Blacki retries one rejected Responses request after invalidating
    that cache. It never switches to a key. Test after rotation using a new
    process and a Luna request. The isolated startup smoke test checks neither
    token exchange nor model access. When rotating a signing key, upload both
    public keys before switching signers and retire the old public key after
    old assertions expire. Disable the mapping to stop new exchanges.

    Set `ROOT_AGENT_MODEL` to one of these catalog ids:

    | Model id | Reasoning efforts |
    | --- | --- |
    | `gpt-6-luna` | `none`, `low`, `medium`, `high`, `xhigh`, `max` |
    | `gpt-6.1-terra` | `none`, `low`, `medium`, `high`, `xhigh`, `max` |
    | `gpt-6.1-sol` | `low`, `medium`, `high`, `xhigh`, `max` |
    | `gpt-6-astra` | `low`, `medium`, `high`, `xhigh`, `max` |

    The legacy form `openrouter/openai/<id>` is still accepted and read as
    `<id>`. Any other `openrouter/...` value stops startup. Requests always set
    `store: false`; see [Model provider data](../architecture.md#model-provider-data).

    Set `ROOT_AGENT_REASONING_EFFORT` to configure the process-wide reasoning
    fallback. Supported values are `max`, `xhigh`, `high`, `medium`, `low`,
    `minimal`, and `none`; leave it unset to inherit the provider default.
    A Telegram chat's explicit thinking selection overrides this fallback for
    that chat. Only configure an effort advertised by the selected model.

=== "Google AI Studio"

    ```dotenv
    ROOT_AGENT_MODEL=gemini-2.5-flash
    GOOGLE_API_KEY=replace-me
    ```

Do not leave a placeholder `OPENAI_API_KEY` active in a Google-only
configuration. Its presence changes the default model when `ROOT_AGENT_MODEL` is
unset, and it lets `/model` select OpenAI models.

## Telegram

| Variable | Default | Purpose |
| --- | --- | --- |
| `TELEGRAM_ENABLED` | `false` | Start Telegram long polling |
| `TELEGRAM_BOT_TOKEN` | unset | Token from BotFather |
| `TELEGRAM_ACCESS_CODE` | unset | Shared code required for new private Telegram chats |
| `CLOUDFLARE_ACCOUNT_ID` | unset | Cloudflare account ID for Telegram voice transcription |
| `CLOUDFLARE_API_TOKEN` | unset | Cloudflare Workers AI API token for Telegram voice transcription |
| `KOKORO_TTS_BASE_URL` | unset | Register private Kokoro speech delivery for Telegram |
| `BROWSER_TAKEOVER_PUBLIC_URL` | unset | HTTPS URL for private Agent Browser takeover |
| `BROWSER_TAKEOVER_TTL_SECONDS` | `300` | One-time takeover lifetime, from 60 to 900 seconds |
| `BROWSER_TAKEOVER_STREAM_PORT` | `9223` | Agent Browser stream port inside each sandbox |

The token is required and format-validated when Telegram is enabled. When
`TELEGRAM_ACCESS_CODE` is set, new users enter it with `/start <access-code>`;
historical private chats with existing Blacki sessions remain authorized, while
groups and topics are rejected. Rotating the code requires code-authorized
users to authenticate again without deleting their stored Blacki data.

Browser takeover is enabled only when `BROWSER_TAKEOVER_PUBLIC_URL` is set.
Put that route behind an authenticated HTTPS reverse proxy on Tailscale. The
tool sends its one-time fragment link directly to the private Telegram chat,
waits for the user to return control, and never includes the link in model
context. The sandbox image must provide the `agent-browser` executable.

`KOKORO_TTS_BASE_URL` is an optional HTTP or HTTPS base URL without a path to
`/v1/audio/speech`; Blacki appends that fixed endpoint. The URL must be
reachable from inside the Blacki container. Do not use `localhost` for a
Kokoro process on another Tailscale host; configure that host's Tailscale IP or
MagicDNS name instead. Plain HTTP is suitable only across a trusted private
network such as the encrypted Tailscale connection. The Telegram root agent
chooses the voice per request and defaults to `af_heart`.

`CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` are an optional pair. When
both are configured, Telegram voice notes are transcribed with Cloudflare
Workers AI's `@cf/openai/whisper-large-v3-turbo` model. The token should have
Workers AI Read and Write permissions. Blacki keeps the downloaded voice note
and provider request payload transient; it does not send the raw voice note to
the normal sandbox/file-ingestion path. The resulting transcript follows the
same conversation-history and logging/privacy policy as ordinary Telegram text.

### Google Health connector

The optional connector is enabled when all three required values are present.
It is exposed only to the Telegram root agent and only accepts private-chat
identities.

| Variable | Default | Purpose |
| --- | --- | --- |
| `GOOGLE_HEALTH_CLIENT_ID` | unset | Server-side Google OAuth web-client ID |
| `GOOGLE_HEALTH_CLIENT_SECRET` | unset | Server-side Google OAuth web-client secret |
| `GOOGLE_HEALTH_REDIRECT_URI` | `http://127.0.0.1:8080/integrations/google-health/callback` | OAuth callback; use HTTPS in production |
| `GOOGLE_HEALTH_TOKEN_ENCRYPTION_KEY` | unset | Fernet key used to encrypt refresh tokens at rest |
| `GOOGLE_HEALTH_SYNC_INTERVAL_HOURS` | `12` | Background sync interval |
| `GOOGLE_HEALTH_MANUAL_REFRESH_COOLDOWN_SECONDS` | `3600` | Per-user on-demand refresh cooldown |
| `GOOGLE_HEALTH_OAUTH_STATE_TTL_SECONDS` | `600` | Lifetime of one-time OAuth state |
| `GOOGLE_HEALTH_ARCHIVE_START_DATE` | Earliest known observation or membership | Optional earlier aggregation history boundary, `YYYY-MM-DD` |

Blacki requests the current Google Health read-only activity/fitness,
health-metrics/measurements, sleep, ECG, irregular rhythm, profile, settings,
and location scopes plus
`googlehealth.nutrition.readonly` and `googlehealth.nutrition.writeonly`. The
read-only scopes support full-history private database ingestion and summaries.
Location is required for exercise TCX exports. Both nutrition scopes are
required for automatic export of future private-chat meal logs, edits, and
deletions. Existing connections must reconnect to request the added scopes;
Blacki separately queues eligible existing local meals after nutrition consent. Do not paste the client
secret or Fernet key into logs, chat, or source control. The callback URL must
exactly match the Google Cloud OAuth client configuration. The Apple
Health-to-Google Health or Fitbit import step is configured separately by the
user and may be incomplete; Blacki does not access HealthKit directly.

The v4 discovery document lists `nutrition-log` as the write data type. Blacki
exports only the fields already present in a meal entry: food name, kcal,
available protein/carbohydrate/fat values, meal type, and the selected local
date. Unknown nutrients are omitted and no food database lookup is performed.
This contract was checked against Google's [Health scopes][health-scopes],
[v4 discovery document][health-discovery], [nutrition data type][health-nutrition],
and [data point REST reference][health-datapoints] before rollout. Do not
enable live health-record writes until the OAuth project has the nutrition
scopes configured and the resulting consent is verified.

[health-scopes]: https://developers.google.com/health/scopes
[health-discovery]: https://health.googleapis.com/$discovery/rest?version=v4
[health-nutrition]: https://developers.google.com/health/data-types/nutrition
[health-datapoints]: https://developers.google.com/health/reference/rest/v4/users.dataTypes.dataPoints

## Search and browser tools

| Variable | Default | Purpose |
| --- | --- | --- |
| `EXA_API_KEY` | unset | Primary Exa search integration |
| `BRAVE_SEARCH_API_KEY` | unset | Brave search fallback |
| `BROWSER_USE_API_KEY` | unset | Browser Use Cloud automation |

These integrations are optional. Their absence should not replace the required
model key.

## Private wiki

Private Telegram memory is enabled by default. Set `BLACKI_WIKI_ENABLED=false`
to disable it for the deployment. Users can pause it with `/memory off`. The wiki is stored in `wiki.db` beside
`tools.db` or the configured `SQLITE_PATH`. Past session search reads the
Telegram ADK SQLite database. [Telegram setup](../telegram-setup.md#private-wiki)

## OpenSandbox

| Variable | Default | Purpose |
| --- | --- | --- |
| `SANDBOX_ENABLED` | `false` | Register code-execution tools |
| `SANDBOX_DOMAIN` | `localhost:9090` | OpenSandbox server address |
| `SANDBOX_API_KEY` | unset | Optional server credential |
| `SANDBOX_TIMEOUT_MINUTES` | `30` | Sandbox lifetime |
| `SANDBOX_MEMORY_LIMIT` | `1Gi` | Per-sandbox memory; Chromium needs headroom |
| `SANDBOX_CPU_LIMIT` | `0.5` | Per-sandbox CPU setting |
| `SANDBOX_IMAGE` | `ghcr.io/queryplanner/blacki-sandbox:latest` | Chromium + agent-browser sandbox image |

The default Blacki sandbox image provides Chromium, a pinned agent-browser,
and the bundled agent-browser usage guides. The `agent_browser` tool runs in
this sandbox only; it never runs on the Blacki host. The Blacki package includes
a published Linux ARM64 manifest.

Running a local OpenSandbox server adds Docker and resource requirements beyond
the Blacki golden path.

## Cloudflare R2 user files

| Variable | Default | Purpose |
| --- | --- | --- |
| `R2_FILES_ENABLED` | `false` | Persist supported Telegram attachments |
| `R2_ENDPOINT_URL` | unset | Account or jurisdiction-specific S3 endpoint |
| `R2_BUCKET_NAME` | unset | Private attachment bucket |
| `R2_ACCESS_KEY_ID` | unset | Bucket-scoped S3 access key |
| `R2_SECRET_ACCESS_KEY` | unset | Bucket-scoped S3 secret |
| `R2_OWNER_HMAC_SECRET` | unset | Secret used to hide Telegram IDs in object keys |
| `R2_FILE_KEY_PREFIX` | `blacki/user-files` | Private object-key prefix |
| `R2_FILE_RETENTION_DAYS` | unset (infinite) | Application availability window |

Create a private R2 bucket and grant Blacki only Object Read & Write
permission for that bucket. Files are retained until the bucket is deleted
unless `R2_FILE_RETENTION_DAYS` is set. If you do set it, also add a matching
R2 lifecycle rule that deletes `blacki/user-files/` objects after the same
number of days — the application only removes its own SQLite catalog rows
once they expire; it never issues a delete against R2 for passive expiry
(explicit user deletion still removes both). Files are catalogued in the
persistent SQLite volume; include that database in backups. R2 credentials
remain in the Blacki host and are never copied into a sandbox.

If R2 is unavailable, Telegram processing can continue with an explicit
temporary-storage warning. If the sandbox is unavailable, a successfully
stored object remains available for a later restore.

## Observability

| Variable | Default | Purpose |
| --- | --- | --- |
| `TELEMETRY_NAMESPACE` | `local` | OpenTelemetry service namespace |
| `OTEL_SEMCONV_STABILITY_OPT_IN` | `gen_ai_latest_experimental` | Use the experimental OpenTelemetry GenAI attributes |
| `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` | `SPAN_ONLY` | Put prompts, messages, and tool definitions on spans |
| `ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS` | `false` | ADK's legacy request and response attributes; off to avoid a second copy |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Unset | Base OTLP/HTTP endpoint; also exports traces, logs, and metrics |
| `OTEL_EXPORTER_OTLP_PROTOCOL` | Unset | Set to `http/protobuf` for OpenObserve and most OTLP/HTTP backends |
| `OTEL_EXPORTER_OTLP_HEADERS` | Unset | OTLP headers, for example `Authorization=Basic%20<token>` |

Blacki sets the three GenAI defaults at startup unless the variable is already
set. The dashboard's model-call views need `gen_ai_latest_experimental` and a
span content mode (`SPAN_ONLY` or `SPAN_AND_EVENT`); startup logs a warning
otherwise. `SPAN_AND_EVENT` also copies the content into
`blacki-telemetry.log`.

Setting `OTEL_EXPORTER_OTLP_ENDPOINT` enables ADK's OTLP exporters for all
three signals and keeps the local files active. The exporter appends
`/v1/traces`, `/v1/logs`, and `/v1/metrics`; do not add a trailing slash. To
export only some signals, set the signal-specific
`OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` or `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT`
instead; those values are used verbatim and must include `/v1/...`. See
[Observability](observability.md) for OpenObserve examples and the privacy
boundary.

## Precedence

For Docker Compose:

1. shell values and `--env-file` drive Compose interpolation;
2. the service's `environment` mapping overrides matching `env_file` values;
3. remaining values come from `ENV_FILE`, which defaults to `.env`.

For local Python, `initialize_environment` loads the nearest `.env` with
`override=True`, so values in that file can replace existing process values.

## Secret handling

- Keep `.env` out of Git; it is already ignored.
- Run `chmod 600 .env` on a multi-user VPS.
- Never include secrets in `docker compose config` output shared with others.
- Rotate a token immediately if it appears in Git, logs, an issue, or chat.
- Prefer provider-scoped, least-privilege credentials.

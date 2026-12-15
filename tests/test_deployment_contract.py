"""Contract tests for the documented Docker Compose deployment path."""

import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

from blacki.core.config import ServerEnv

REPO_ROOT = Path(__file__).resolve().parents[1]
BASH_EXECUTABLE = shutil.which("bash")
DOCKER_EXECUTABLE = shutil.which("docker")
COMPOSE_ENV_WRITER = REPO_ROOT / "scripts" / "write_compose_env.py"


def _read(relative_path: str) -> str:
    return (REPO_ROOT / relative_path).read_text()


def _load_yaml(relative_path: str) -> dict[str, Any]:
    loaded = yaml.safe_load(_read(relative_path))
    assert isinstance(loaded, dict)
    return loaded


def _parse_env(relative_path: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in _read(relative_path).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", maxsplit=1)
        values[key] = value
    return values


def _nav_targets(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [target for item in value for target in _nav_targets(item)]
    if isinstance(value, dict):
        return [target for item in value.values() for target in _nav_targets(item)]
    return []


def test_docker_context_is_an_explicit_allowlist() -> None:
    """Secrets, state, and unrelated files must stay out of Docker builds."""
    rules = {
        line
        for line in _read(".dockerignore").splitlines()
        if line and not line.startswith("#")
    }

    assert rules == {
        "*",
        "!Dockerfile",
        "!entrypoint.sh",
        "!pyproject.toml",
        "!uv.lock",
        "!src/",
        "!src/**",
        "src/.adk/",
        "src/**/.adk/",
    }
    assert "!.env" not in rules


def test_litellm_is_absent_from_declared_and_locked_dependencies() -> None:
    """Keep the removed LiteLLM dependency out of runtime and dev installs."""
    pyproject = tomllib.loads(_read("pyproject.toml"))
    declared = [
        dependency.lower()
        for dependency in (
            pyproject["project"]["dependencies"] + pyproject["dependency-groups"]["dev"]
        )
    ]
    assert not any("litellm" in dependency for dependency in declared)

    lock = tomllib.loads(_read("uv.lock"))
    package_names = {package["name"] for package in lock["package"]}
    assert "litellm" not in package_names


def test_otlp_http_exporter_is_a_declared_dependency() -> None:
    """Remote OTLP export needs the HTTP exporter ADK imports at startup."""
    pyproject = tomllib.loads(_read("pyproject.toml"))
    declared = [
        dependency.lower() for dependency in pyproject["project"]["dependencies"]
    ]

    assert any(
        dependency.startswith("opentelemetry-exporter-otlp-proto-http")
        for dependency in declared
    )

    lock = tomllib.loads(_read("uv.lock"))
    package_names = {package["name"] for package in lock["package"]}
    assert "opentelemetry-exporter-otlp-proto-http" in package_names


def test_minimal_environment_is_safe_and_complete() -> None:
    """The golden-path sample selects one provider and private host defaults."""
    values = _parse_env(".env.minimal")

    assert values["AGENT_NAME"] == "replace-me"
    assert values["ROOT_AGENT_MODEL"] == "gpt-6-luna"
    assert values["OPENAI_API_KEY"] == "replace-me"
    assert "GOOGLE_API_KEY" not in values
    assert values["TELEGRAM_ENABLED"] == "true"
    assert values["TELEGRAM_BOT_TOKEN"] == "replace-me"  # noqa: S105
    assert "BIND_ADDRESS" not in values
    assert values["HOST_BIND_IP"] == "127.0.0.1"
    assert values["SERVE_WEB_INTERFACE"] == "false"
    assert values["RELOAD_AGENTS"] == "false"
    assert values["OTEL_SEMCONV_STABILITY_OPT_IN"] == "gen_ai_latest_experimental"
    assert values["OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"] == "SPAN_ONLY"
    assert "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS" not in values
    assert values["LOG_LEVEL"] == "INFO"


def test_full_environment_does_not_activate_fake_optional_credentials() -> None:
    """The full sample must not enable multiple providers or Telegram by accident."""
    values = _parse_env(".env.example")

    assert values["OPENAI_API_KEY"] == "replace-me"
    assert "GOOGLE_API_KEY" not in values
    assert values["TELEGRAM_ENABLED"] == "false"
    assert "TELEGRAM_BOT_TOKEN" not in values
    assert values["HOST_BIND_IP"] == "127.0.0.1"
    assert values["HOST"] == "127.0.0.1"
    assert values["OTEL_SEMCONV_STABILITY_OPT_IN"] == "gen_ai_latest_experimental"
    assert values["OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"] == "SPAN_ONLY"
    assert "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS" not in values


def test_compose_defaults_are_private_persistent_and_live() -> None:
    """Compose must encode the supported VPS safety and persistence contract."""
    service = _load_yaml("compose.yaml")["services"]["agent"]

    assert service["image"] == "${IMAGE:-blacki:local}"
    assert "ports" not in service
    assert service["environment"]["AGENT_NAME"].startswith("${AGENT_NAME:?")
    assert service["environment"]["SERVE_WEB_INTERFACE"] == (
        "${SERVE_WEB_INTERFACE:-false}"
    )
    assert service["environment"]["RELOAD_AGENTS"] == "${RELOAD_AGENTS:-false}"
    assert service["env_file"] == ["${ENV_FILE:-.env}"]
    assert service["restart"] == "${RESTART_POLICY:-unless-stopped}"
    assert service["logging"] == {
        "driver": "json-file",
        "options": {"max-size": "10m", "max-file": "3"},
    }

    assert set(service["volumes"]) == {
        "./.adk_state:/app/src/.adk",
        "./data:/app/data",
        "./logs:/app/logs",
    }

    health_command = " ".join(service["healthcheck"]["test"])
    assert "urllib.request.urlopen" in health_command
    assert "/ready" in health_command


def test_runtime_prepares_every_persistent_mount() -> None:
    """Dockerfile and entrypoint ownership setup must match Compose volumes."""
    dockerfile = _read("Dockerfile")
    entrypoint = _read("entrypoint.sh")

    for container_path in ("/app/src/.adk", "/app/data", "/app/logs"):
        assert container_path in dockerfile
        assert container_path in entrypoint

    assert 'exec runuser -u app -- "$@"' in entrypoint


def test_mkdocs_navigation_targets_existing_files() -> None:
    """Every page in the declared information architecture must exist."""
    config = _load_yaml("mkdocs.yml")
    targets = _nav_targets(config["nav"])

    assert targets
    assert "index.md" in targets
    missing = [
        target for target in targets if not (REPO_ROOT / "docs" / target).is_file()
    ]
    assert missing == []


def test_documentation_deployment_triggers_on_its_own_workflow() -> None:
    """Pages changes must deploy the workflow that defines them."""
    workflow = _read(".github/workflows/docs-pages.yml")

    assert workflow.count('".github/workflows/docs-pages.yml"') == 1

    for required in (
        "mkdocs build --strict",
        "actions/upload-pages-artifact@v4",
        "actions/deploy-pages@v4",
    ):
        assert required in workflow


def test_server_environment_is_covered_by_configuration_reference() -> None:
    """Required runtime settings should not silently disappear from the docs."""
    reference = _read("docs/base-infra/environment-variables.md")
    aliases = {
        field.alias
        for field in ServerEnv.model_fields.values()
        if isinstance(field.alias, str)
    }

    assert aliases
    assert all(f"`{alias}`" in reference for alias in aliases)


def test_readme_exposes_the_complete_first_run() -> None:
    """A developer should reach a running container from the repository front page."""
    readme = _read("README.md")

    for command in (
        "cp .env.minimal .env",
        "docker compose -f compose.yaml -f compose.prod.yaml config --quiet",
        "docker compose -f compose.yaml -f compose.prod.yaml up --build -d",
        "docker compose -f compose.yaml -f compose.prod.yaml ps",
    ):
        assert command in readme

    assert "127.0.0.1" in readme
    assert "docs/DEPLOYMENT.md" in readme


def test_operations_document_automated_deployment_safety() -> None:
    """Operators must know the smoke-test boundary and rollback behavior."""
    operations = _read("docs/operations.md")

    for required in (
        "compose.smoke.yaml",
        "forces Telegram off",
        "exact image digest",
        "automatically restores",
        "Automatic rollback is unavailable",
    ):
        assert required in operations


def test_compose_env_serializer_preserves_secret_characters(tmp_path: Path) -> None:
    """Transferred secrets must reach a container without interpolation."""
    assert DOCKER_EXECUTABLE is not None
    sample_value = "dollar$VAR${OTHER} quote\" single' backslash\\ space & equals="
    env_file = tmp_path / "deploy.env"
    compose_file = tmp_path / "compose.yaml"
    project_name = f"blacki-env-{os.getpid()}"

    subprocess.run(  # noqa: S603 - current test interpreter is trusted
        [sys.executable, str(COMPOSE_ENV_WRITER), str(env_file), "SECRET"],
        env={**os.environ, "SECRET": sample_value},
        check=True,
        capture_output=True,
        text=True,
    )
    compose_file.write_text(
        "services:\n"
        "  agent:\n"
        "    image: blacki:contract-test\n"
        f"    env_file:\n      - {env_file}\n"
        "    entrypoint: []\n"
        "    command:\n"
        "      - python\n"
        "      - -c\n"
        "      - import os; print(os.environ['SECRET'], end='')\n"
    )
    result = subprocess.run(  # noqa: S603 - executable resolved with shutil.which
        [
            DOCKER_EXECUTABLE,
            "compose",
            "--project-name",
            project_name,
            "--env-file",
            str(env_file),
            "-f",
            str(compose_file),
            "config",
            "--format",
            "json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    service = yaml.safe_load(result.stdout)["services"]["agent"]

    assert env_file.stat().st_mode & 0o777 == 0o600
    # Canonical Compose output escapes literal dollars for safe re-parsing.
    assert service["environment"]["SECRET"] == sample_value.replace("$", "$$")
    assert env_file.read_text() == (
        'SECRET="dollar$$VAR$${OTHER} quote\\" single\' '
        'backslash\\\\ space & equals="\n'
    )

    image = subprocess.run(  # noqa: S603 - executable resolved with shutil.which
        [DOCKER_EXECUTABLE, "image", "inspect", "blacki:contract-test"],
        check=False,
        capture_output=True,
        text=True,
    )
    if image.returncode != 0:
        pytest.skip(
            "runtime round-trip requires the deployment-contract production image"
        )
    try:
        runtime = subprocess.run(  # noqa: S603 - executable resolved with shutil.which
            [
                DOCKER_EXECUTABLE,
                "compose",
                "--project-name",
                project_name,
                "--env-file",
                str(env_file),
                "-f",
                str(compose_file),
                "run",
                "--rm",
                "--no-deps",
                "agent",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    finally:
        subprocess.run(  # noqa: S603 - executable resolved with shutil.which
            [
                DOCKER_EXECUTABLE,
                "compose",
                "--project-name",
                project_name,
                "--env-file",
                str(env_file),
                "-f",
                str(compose_file),
                "down",
                "--remove-orphans",
            ],
            check=False,
            capture_output=True,
            text=True,
        )

    assert runtime.stdout == sample_value


@pytest.mark.parametrize("unsafe_character", ["\r", "\n"])
def test_compose_env_serializer_rejects_line_injection(
    tmp_path: Path,
    unsafe_character: str,
) -> None:
    """Control characters must not create extra dotenv assignments."""
    env_file = tmp_path / "deploy.env"
    result = subprocess.run(  # noqa: S603 - current test interpreter is trusted
        [sys.executable, str(COMPOSE_ENV_WRITER), str(env_file), "SECRET"],
        env={**os.environ, "SECRET": f"before{unsafe_character}after"},
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert "cannot contain NUL or line breaks" in result.stderr
    assert not env_file.exists()


def test_deployment_ci_covers_the_contract_and_native_image_build() -> None:
    """Relevant files must trigger checks that exercise docs, Compose, and Docker."""
    workflow = _read(".github/workflows/developer-experience.yml")

    for path in (
        '".dockerignore"',
        '".env.example"',
        '"Dockerfile"',
        '"compose.yaml"',
        '"compose.dev.yaml"',
        '"compose.prod.yaml"',
        '"compose.smoke.yaml"',
        '"docs/**"',
        '"scripts/write_compose_env.py"',
        '"setup.sh"',
        '"src/**"',
    ):
        assert workflow.count(path) == 2

    for command in (
        "mkdocs build --strict",
        "pytest tests/test_deployment_contract.py",
        "-f compose.yaml -f compose.prod.yaml config --quiet",
        "-f compose.yaml -f compose.dev.yaml config --quiet",
        "docker build --tag blacki:contract-test .",
        "-f compose.smoke.yaml up -d",
        'docker exec "$CONTAINER_ID" python -c',
    ):
        assert command in workflow

    assert workflow.index("docker build --tag blacki:contract-test .") < (
        workflow.index("pytest tests/test_deployment_contract.py")
    )


def test_smoke_overlay_is_isolated_and_side_effect_free() -> None:
    """Startup smoke tests must not share state or start external integrations."""
    service = _load_yaml("compose.smoke.yaml")["services"]["agent"]

    assert service["image"].startswith("${IMAGE:")
    assert service["env_file"] == ["${ENV_FILE:-.env}"]
    assert service["restart"] == "no"
    assert "volumes" not in service
    assert "ports" not in service
    assert service["environment"] == {
        "HOST": "0.0.0.0",  # noqa: S104 - no host port is published
        "PORT": 8080,
        "RELOAD_AGENTS": "false",
        "SERVE_WEB_INTERFACE": "false",
        "TELEGRAM_ENABLED": "false",
    }


def test_production_deployment_preflights_before_stopping_service() -> None:
    """The candidate image and environment must pass before downtime begins."""
    workflow = _read(".github/workflows/docker-publish.yml")
    workflow_config = _load_yaml(".github/workflows/docker-publish.yml")
    deploy_concurrency = workflow_config["jobs"]["deploy"]["concurrency"]
    deployment = workflow[
        workflow.index(
            'git -c advice.detachedHead=false checkout --detach "$DEPLOY_SHA"'
        ) :
    ]
    ordered_steps = (
        'git -c advice.detachedHead=false checkout --detach "$DEPLOY_SHA"',
        'cp "$DEPLOY_ENV_FILE" .env.next',
        'docker pull "$IMAGE_NAME"',
        "--env-file .env.next -f compose.smoke.yaml up -d",
        '"$SMOKE_CONTAINER_ID" "Candidate"',
        "cleanup_smoke",
        "PROMOTION_STARTED=true",
        "down --remove-orphans",
        "mv .env.next .env",
        "-f compose.yaml -f compose.prod.yaml up -d",
        '"$HOST_BIND_IP" "$HOST_PORT"',
        '"$PROMOTED_CONTAINER_ID" "Promoted deployment"',
        "DEPLOYMENT_HEALTHY=true",
        "docker image prune -af",
    )
    positions = [deployment.index(step) for step in ordered_steps]

    assert positions == sorted(positions)
    assert deploy_concurrency == {
        "group": "blacki-production",
        "cancel-in-progress": False,
    }
    assert "trap cleanup EXIT" in workflow
    assert "trap cleanup_transfer EXIT" in workflow
    assert 'rm -f "$PROJECT_DIR/.env.next"' in workflow
    assert 'rm -f "$ROLLBACK_ENV"' in workflow
    assert "/tmp/deploy.env" not in workflow
    assert "/tmp/ghcr.token" not in workflow
    assert "umask 077" in workflow
    assert 'mktemp -d "${RUNNER_TEMP}/blacki-deploy.XXXXXX"' in workflow
    assert 'mktemp -d "$HOME/.blacki-deploy/run.XXXXXX"' in workflow
    assert 'chmod 600 "$transfer_dir/deploy.env"' in workflow
    assert "python3 scripts/write_compose_env.py" in workflow
    assert "PREVIOUS_REVISION=$(git rev-parse HEAD)" in workflow
    assert "PREVIOUS_IMAGE=$(" in workflow
    assert 'cp .env "$ROLLBACK_ENV"' in workflow
    assert "rollback_deployment" in workflow
    assert "Stopping failed promoted deployment" in workflow
    assert "CHECKOUT_CHANGED=true" in workflow
    assert 'elif [ "$CHECKOUT_CHANGED" = true ]' in workflow
    assert "Automatic rollback failed" in workflow
    assert "Preserved rollback environment at $ROLLBACK_ENV" in workflow
    assert "down --remove-orphans 2>/dev/null || true" not in workflow
    assert "docker system prune" not in workflow
    assert "--volumes" not in workflow
    assert "git pull" not in workflow
    assert "image-digest: ${{ steps.build-push.outputs.digest }}" in workflow
    assert "DEPLOY_SHA: ${{ github.sha }}" in workflow
    assert "IMAGE_DIGEST: ${{ needs.build.outputs.image-digest }}" in workflow
    assert 'IMAGE_NAME="ghcr.io/queryplanner/blacki@${IMAGE_DIGEST}"' in workflow
    assert 'printf \'IMAGE="%s"\\n\' "$IMAGE_NAME"' in workflow
    assert 'printf \'DEPLOY_SHA="%s"\\n\' "$DEPLOY_SHA"' in workflow
    assert "HOST_BIND_IP: ${{ secrets.HOST_BIND_IP }}" in workflow
    assert "HOST_BIND_IP=$(" in workflow
    assert "DEPLOY_HOST_BIND_IP=$(" in workflow
    assert '"$DEPLOY_ENV_FILE"' in workflow
    assert 'curl -sf "http://${ACTIVE_HOST_BIND_IP}:${HOST_PORT}/ready"' in workflow
    assert 'curl -sf "http://${host}:${port}/ready"' in workflow
    assert "HOST_BIND_IP=127.0.0.1" in workflow
    assert 'printf \'HOST_BIND_IP="%s"\\n\' "$HOST_BIND_IP"' in workflow
    assert 'SMOKE_PROJECT="${PROJECT_NAME}-smoke-${DEPLOY_SHA:0:12}-$$"' in workflow
    assert "source /tmp/deploy.env" not in workflow
    assert '--password-stdin < "$GHCR_TOKEN_FILE"' in workflow
    assert "TELEGRAM_ENABLED=false" not in workflow
    assert "--env OPENAI_API_KEY" not in workflow


def test_production_deployment_serializes_host_bind_secret() -> None:
    """The private interface secret must reach the remote Compose environment."""
    workflow = _load_yaml(".github/workflows/docker-publish.yml")
    deploy_step = next(
        step
        for step in workflow["jobs"]["deploy"]["steps"]
        if step["name"] == "Deploy to Server via Tailscale"
    )
    deploy_script = deploy_step["run"]
    writer_start = deploy_script.index("python3 scripts/write_compose_env.py")
    writer_end = deploy_script.index("printf '%s' \"$GH_TOKEN\"")
    writer_names = deploy_script[writer_start:writer_end].split()

    assert deploy_step["env"]["HOST_BIND_IP"] == "${{ secrets.HOST_BIND_IP }}"
    assert "HOST_BIND_IP" in writer_names
    for name in ("OPENAI_IDENTITY_PROVIDER_ID", "OPENAI_SERVICE_ACCOUNT_ID"):
        assert deploy_step["env"][name] == "${{ vars." + name + " }}"
        assert name in writer_names
    for name in ("OPENAI_API_KEY", "OPENAI_API_KEY_STANDBY"):
        assert deploy_step["env"][name] == (
            "${{ !vars.OPENAI_IDENTITY_PROVIDER_ID && !vars.OPENAI_SERVICE_ACCOUNT_ID "
            "&& secrets." + name + " || '' }}"
        )
        assert name in writer_names
    assert 'identity_dir="$HOME/.local/share/blacki-oidc/issued"' in deploy_script
    assert deploy_script.index('! -s "$identity_dir/token"') < deploy_script.index(
        "SMOKE_STARTED=true"
    )
    assert _load_yaml("compose.prod.yaml")["services"]["agent"]["volumes"] == [
        "${OPENAI_OIDC_SOURCE:-empty-oidc}:/run/blacki-oidc:ro"
    ]
    assert 'HOST_BIND_IP="$DEPLOY_HOST_BIND_IP"' in deploy_script


def test_production_deployment_serializes_telegram_access_code() -> None:
    """The Telegram access-control secret must reach the remote Compose environment."""
    workflow = _load_yaml(".github/workflows/docker-publish.yml")
    deploy_step = next(
        step
        for step in workflow["jobs"]["deploy"]["steps"]
        if step["name"] == "Deploy to Server via Tailscale"
    )
    deploy_script = deploy_step["run"]
    writer_start = deploy_script.index("python3 scripts/write_compose_env.py")
    writer_end = deploy_script.index("printf '%s' \"$GH_TOKEN\"")
    writer_names = deploy_script[writer_start:writer_end].split()

    assert deploy_step["env"]["TELEGRAM_ACCESS_CODE"] == (
        "${{ secrets.TELEGRAM_ACCESS_CODE }}"
    )
    assert "TELEGRAM_ACCESS_CODE" in writer_names


def test_production_deployment_shell_is_valid_bash() -> None:
    """Nested staging and preflight heredocs must remain valid shell syntax."""
    assert BASH_EXECUTABLE is not None
    workflow = _load_yaml(".github/workflows/docker-publish.yml")
    steps = workflow["jobs"]["deploy"]["steps"]
    deploy_step = next(
        step for step in steps if step["name"] == "Deploy to Server via Tailscale"
    )
    deploy_script = deploy_step["run"]
    assert isinstance(deploy_script, str)

    subprocess.run(  # noqa: S603 - executable resolved with shutil.which
        [BASH_EXECUTABLE, "-n"],
        input=deploy_script,
        check=True,
        capture_output=True,
        text=True,
    )


def test_production_deployment_serializes_kokoro_tts_endpoint() -> None:
    """The private Kokoro endpoint must survive deployment."""
    workflow = _load_yaml(".github/workflows/docker-publish.yml")
    deploy_step = next(
        step
        for step in workflow["jobs"]["deploy"]["steps"]
        if step["name"] == "Deploy to Server via Tailscale"
    )
    deploy_script = deploy_step["run"]
    writer_start = deploy_script.index("python3 scripts/write_compose_env.py")
    writer_end = deploy_script.index("printf '%s' \"$GH_TOKEN\"")
    writer_names = deploy_script[writer_start:writer_end].split()

    setting = "KOKORO_TTS_BASE_URL"
    assert deploy_step["env"][setting] == f"${{{{ secrets.{setting} }}}}"
    assert setting in writer_names
    assert "KOKORO_TTS_VOICE" not in deploy_step["env"]
    assert "KOKORO_TTS_VOICE" not in writer_names


def test_production_publishes_miniapp_on_loopback_only() -> None:
    """Serve proxies only to 127.0.0.1, so the Mini App stays off HOST_BIND_IP."""
    service = _load_yaml("compose.prod.yaml")["services"]["agent"]

    assert service["ports"] == [
        "${HOST_BIND_IP:-127.0.0.1}:${HOST_PORT:-8080}:8080",
        "127.0.0.1:8443:8090",
    ]
    # The container binds all interfaces; the host publish above is loopback only.
    assert service["environment"]["MINIAPP_HOST"] == "0.0.0.0"  # noqa: S104
    assert service["environment"]["MINIAPP_PORT"] == "8090"


def test_production_deployment_serializes_miniapp_public_url() -> None:
    """The Mini App's HTTPS address must survive each regenerated .env."""
    workflow = _load_yaml(".github/workflows/docker-publish.yml")
    deploy_step = next(
        step
        for step in workflow["jobs"]["deploy"]["steps"]
        if step["name"] == "Deploy to Server via Tailscale"
    )
    deploy_script = deploy_step["run"]
    writer_start = deploy_script.index("python3 scripts/write_compose_env.py")
    writer_end = deploy_script.index("printf '%s' \"$GH_TOKEN\"")
    writer_names = deploy_script[writer_start:writer_end].split()

    assert deploy_step["env"]["MINIAPP_PUBLIC_URL"] == (
        "${{ secrets.MINIAPP_PUBLIC_URL }}"
    )
    assert "MINIAPP_PUBLIC_URL" in writer_names


def test_production_deployment_serializes_cloudflare_whisper_settings() -> None:
    """Cloudflare Workers AI credentials must reach production Compose."""
    workflow = _load_yaml(".github/workflows/docker-publish.yml")
    deploy_step = next(
        step
        for step in workflow["jobs"]["deploy"]["steps"]
        if step["name"] == "Deploy to Server via Tailscale"
    )
    deploy_script = deploy_step["run"]
    writer_start = deploy_script.index("python3 scripts/write_compose_env.py")
    writer_end = deploy_script.index("printf '%s' \"$GH_TOKEN\"")
    writer_names = deploy_script[writer_start:writer_end].split()

    for setting in ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"):
        assert deploy_step["env"][setting] == f"${{{{ secrets.{setting} }}}}"
        assert setting in writer_names


def test_production_deployment_serializes_google_health_settings() -> None:
    """Google Health OAuth secrets must reach the remote Compose environment."""
    workflow = _load_yaml(".github/workflows/docker-publish.yml")
    deploy_step = next(
        step
        for step in workflow["jobs"]["deploy"]["steps"]
        if step["name"] == "Deploy to Server via Tailscale"
    )
    deploy_script = deploy_step["run"]
    writer_start = deploy_script.index("python3 scripts/write_compose_env.py")
    writer_end = deploy_script.index("printf '%s' \"$GH_TOKEN\"")
    writer_names = deploy_script[writer_start:writer_end].split()

    for setting in (
        "GOOGLE_HEALTH_CLIENT_ID",
        "GOOGLE_HEALTH_CLIENT_SECRET",
        "GOOGLE_HEALTH_REDIRECT_URI",
        "GOOGLE_HEALTH_TOKEN_ENCRYPTION_KEY",
    ):
        assert deploy_step["env"][setting] == f"${{{{ secrets.{setting} }}}}"
        assert setting in writer_names


def test_production_deployment_serializes_otlp_export_settings() -> None:
    """OTLP credentials must reach the remote Compose environment."""
    workflow = _load_yaml(".github/workflows/docker-publish.yml")
    deploy_step = next(
        step
        for step in workflow["jobs"]["deploy"]["steps"]
        if step["name"] == "Deploy to Server via Tailscale"
    )
    deploy_script = deploy_step["run"]
    writer_start = deploy_script.index("python3 scripts/write_compose_env.py")
    writer_end = deploy_script.index("printf '%s' \"$GH_TOKEN\"")
    writer_names = deploy_script[writer_start:writer_end].split()

    for setting in (
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_PROTOCOL",
        "OTEL_EXPORTER_OTLP_HEADERS",
    ):
        assert deploy_step["env"][setting] == f"${{{{ secrets.{setting} }}}}"
        assert setting in writer_names


def test_ci_startup_smoke_shell_is_valid_bash() -> None:
    """The production-image startup check must remain valid executable Bash."""
    assert BASH_EXECUTABLE is not None
    workflow = _load_yaml(".github/workflows/developer-experience.yml")
    steps = workflow["jobs"]["deployment-contract"]["steps"]
    smoke_step = next(
        step for step in steps if step["name"] == "Smoke test production startup"
    )
    smoke_script = smoke_step["run"]
    assert isinstance(smoke_script, str)

    subprocess.run(  # noqa: S603 - executable resolved with shutil.which
        [BASH_EXECUTABLE, "-n"],
        input=smoke_script,
        check=True,
        capture_output=True,
        text=True,
    )


def test_production_overlay_defeats_hostile_environment_overrides() -> None:
    """Rendered production Compose must stay private and disable dev features."""
    assert DOCKER_EXECUTABLE is not None
    environment = {
        **os.environ,
        "BIND_ADDRESS": "0.0.0.0",  # noqa: S104 - hostile input under test
        "ENV_FILE": ".env.minimal",
        "RELOAD_AGENTS": "true",
        "SERVE_WEB_INTERFACE": "true",
    }
    result = subprocess.run(  # noqa: S603 - executable resolved with shutil.which
        [
            DOCKER_EXECUTABLE,
            "compose",
            "--env-file",
            ".env.minimal",
            "-f",
            "compose.yaml",
            "-f",
            "compose.prod.yaml",
            "config",
        ],
        cwd=REPO_ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    service = yaml.safe_load(result.stdout)["services"]["agent"]

    assert service["environment"]["SERVE_WEB_INTERFACE"] == "false"
    assert service["environment"]["RELOAD_AGENTS"] == "false"
    assert service["ports"] == [
        {
            "mode": "ingress",
            "host_ip": "127.0.0.1",
            "target": 8080,
            "published": "8080",
            "protocol": "tcp",
        },
        {
            "mode": "ingress",
            "host_ip": "127.0.0.1",
            "target": 8090,
            "published": "8443",
            "protocol": "tcp",
        },
    ]


def test_development_overlay_is_loopback_only() -> None:
    """Local development enables the UI without exposing it on every interface."""
    assert DOCKER_EXECUTABLE is not None
    result = subprocess.run(  # noqa: S603 - executable resolved with shutil.which
        [
            DOCKER_EXECUTABLE,
            "compose",
            "--env-file",
            ".env.minimal",
            "-f",
            "compose.yaml",
            "-f",
            "compose.dev.yaml",
            "config",
        ],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "BIND_ADDRESS": "0.0.0.0",  # noqa: S104 - hostile input under test
            "ENV_FILE": ".env.minimal",
        },
        check=True,
        capture_output=True,
        text=True,
    )
    service = yaml.safe_load(result.stdout)["services"]["agent"]

    assert service["environment"]["SERVE_WEB_INTERFACE"] == "true"
    assert service["environment"]["RELOAD_AGENTS"] == "true"
    assert service["ports"][0]["host_ip"] == "127.0.0.1"


def test_production_overlay_supports_a_specific_tailscale_bind() -> None:
    """Operators can publish only the host's private Tailscale interface."""
    assert DOCKER_EXECUTABLE is not None
    result = subprocess.run(  # noqa: S603 - executable resolved with shutil.which
        [
            DOCKER_EXECUTABLE,
            "compose",
            "--env-file",
            ".env.minimal",
            "-f",
            "compose.yaml",
            "-f",
            "compose.prod.yaml",
            "config",
        ],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "ENV_FILE": ".env.minimal",
            "HOST_BIND_IP": "100.64.0.42",
        },
        check=True,
        capture_output=True,
        text=True,
    )
    service = yaml.safe_load(result.stdout)["services"]["agent"]

    assert service["ports"][0]["host_ip"] == "100.64.0.42"


def test_owner_deployment_cannot_run_from_a_fork() -> None:
    """The Tailscale deployment is private to the QueryPlanner repository."""
    workflow = _read(".github/workflows/docker-publish.yml")

    assert "github.repository == 'QueryPlanner/blacki'" in workflow


def test_legacy_host_service_and_setup_are_not_presented_as_golden_paths() -> None:
    """Hardcoded host automation must carry an explicit warning."""
    service = _read("systemd/agent.service")
    deployment_guide = _read("docs/DEPLOYMENT.md")

    assert service.startswith("# Legacy example only.")
    assert "Do not run setup.sh unattended" in deployment_guide
    assert "not the supported first-deployment path" in deployment_guide
    assert "docker compose -f compose.yaml -f compose.prod.yaml up -d" in _read(
        "setup.sh"
    )

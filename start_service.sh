#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
service_dir="$repo_dir/service"
python_bin="${SERVICE_PYTHON:-python3}"
export SERVICE_PORT="${SERVICE_PORT:-8000}"
wait_timeout="${SERVICE_WAIT_TIMEOUT:-300}"
build_network="${SERVICE_BUILD_NETWORK:-}"
fetch_models="${SERVICE_FETCH_MODELS:-1}"

fail() {
    printf '[service] %s\n' "$*" >&2
    exit 1
}

[[ $# -eq 0 ]] || fail "Настройки передаются через переменные окружения."
[[ "$SERVICE_PORT" =~ ^[0-9]+$ ]] || fail "SERVICE_PORT должен быть числом."
(( 10#$SERVICE_PORT >= 1 && 10#$SERVICE_PORT <= 65535 )) || fail "SERVICE_PORT должен быть от 1 до 65535."
[[ "$wait_timeout" =~ ^[1-9][0-9]*$ ]] || fail "SERVICE_WAIT_TIMEOUT должен быть положительным числом."
[[ -z "$build_network" || "$build_network" == host ]] || fail "SERVICE_BUILD_NETWORK поддерживает только host."
[[ "$fetch_models" == 0 || "$fetch_models" == 1 ]] || fail "SERVICE_FETCH_MODELS должен быть 0 или 1."
if [[ -n "${COMPOSE_PROJECT_NAME:-}" ]]; then
    [[ "$COMPOSE_PROJECT_NAME" =~ ^[a-z0-9][a-z0-9_-]*$ ]] || fail "Некорректный COMPOSE_PROJECT_NAME."
fi
command -v "$python_bin" >/dev/null 2>&1 || fail "Нужен Python 3.11+: задайте SERVICE_PYTHON."
"$python_bin" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' ||
    fail "Нужен Python 3.11+: задайте SERVICE_PYTHON."

if [[ -n "${DOCKER_COMPOSE:-}" ]]; then
    read -r -a compose <<< "$DOCKER_COMPOSE"
    "${compose[@]}" version >/dev/null 2>&1 || fail "DOCKER_COMPOSE недоступен."
    "${compose[@]}" ls --format json >/dev/null 2>&1 ||
        fail "Compose не может подключиться к Docker. Запустите Docker отдельно."
elif command -v docker >/dev/null 2>&1 &&
    docker compose version >/dev/null 2>&1 &&
    docker info >/dev/null 2>&1; then
    compose=(docker compose)
elif command -v sudo >/dev/null 2>&1 &&
    sudo -n docker compose version >/dev/null 2>&1 &&
    sudo -n docker info >/dev/null 2>&1; then
    compose=(sudo -n docker compose)
else
    fail "Docker Compose или доступ к Docker недоступны. Запустите Docker отдельно."
fi

printf '[service] Проверяю модели и их SHA256.\n'
if [[ "$fetch_models" == 1 ]]; then
    "$python_bin" "$service_dir/download_models.py"
fi
"$python_bin" - "$service_dir" <<'PY'
import os
from pathlib import Path
import runpy
import secrets
import stat
import sys
import tempfile

service = Path(sys.argv[1])
metadata = runpy.run_path(str(service / "download_models.py"))
artifacts = metadata["ARTIFACTS"]
for name, _, expected in metadata["FILES"]:
    path = artifacts / name
    if not path.is_file():
        raise SystemExit(
            f"Нет модели {name}. Выполните ячейку загрузки моделей в ноутбуке "
            "или уберите SERVICE_FETCH_MODELS=0 для автозагрузки."
        )
    if metadata["sha256"](path) != expected:
        raise SystemExit(f"{name}: локальный SHA256 не совпадает с ожидаемым.")
print("[service] Все локальные модели прошли SHA256-проверку.")
paths = [(artifacts, 0o555)] + [(artifacts / item[0], 0o444) for item in metadata["FILES"]]
for path, required in paths:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode):
        raise SystemExit("Публичные модели и их каталог не должны быть симлинками.")
    mode = stat.S_IMODE(info.st_mode)
    if info.st_uid == os.geteuid():
        if mode & required != required:
            path.chmod(mode | required)
    elif mode & required != required:
        raise SystemExit("Публичные модели недоступны контейнеру: проверьте права владельца.")

env = service / ".env"
if os.path.lexists(env):
    if not stat.S_ISREG(env.lstat().st_mode):
        raise SystemExit("service/.env должен быть обычным файлом.")
    print("[service] Использую существующий .env без изменений.")
else:
    values = {"JWT_SECRET": secrets.token_hex(32), "POSTGRES_PASSWORD": secrets.token_hex(24)}
    rows = []
    for line in (service / ".env.example").read_text().splitlines():
        key = line.partition("=")[0].strip()
        rows.append(f"{key}={values.pop(key)}" if key in values else line)
    rows.extend(f"{key}={value}" for key, value in values.items())
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=service, prefix=".env.", delete=False) as stream:
            temporary = Path(stream.name)
            os.fchmod(stream.fileno(), 0o600)
            stream.write("\n".join(rows) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, env)
            print("[service] Создан service/.env с правами 0600.")
        except FileExistsError:
            if not stat.S_ISREG(env.lstat().st_mode):
                raise SystemExit("service/.env должен быть обычным файлом.")
            print("[service] Использую существующий .env без изменений.")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
PY

override=""
runtime_env=""
cleanup() {
    if [[ -n "$override" ]]; then
        rm -f -- "$override"
    fi
    if [[ -n "$runtime_env" ]]; then
        rm -f -- "$runtime_env"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

runtime_env="$(mktemp "${TMPDIR:-/tmp}/deepfake-env.XXXXXX")"
printf 'SERVICE_PORT=%d\n' "$((10#$SERVICE_PORT))" > "$runtime_env"
compose_args=(--project-directory "$service_dir" --env-file "$service_dir/.env" --env-file "$runtime_env" -f "$service_dir/compose.yaml")
if [[ -n "${COMPOSE_PROJECT_NAME:-}" ]]; then
    compose_args+=(--project-name "$COMPOSE_PROJECT_NAME")
fi
if [[ "$build_network" == host ]]; then
    override="$(mktemp "${TMPDIR:-/tmp}/deepfake-compose.XXXXXX")"
    printf 'services:\n  api:\n    build:\n      network: host\n' > "$override"
    compose_args+=(-f "$override")
    printf '[service] Для сборки выбран network=host.\n'
fi

printf '[service] Запускаю Compose; project=%s, port=%s.\n' "${COMPOSE_PROJECT_NAME:-service}" "$SERVICE_PORT"
"${compose[@]}" "${compose_args[@]}" up -d --build --wait --wait-timeout "$wait_timeout"
printf '[service] Сервис готов: http://127.0.0.1:%s/docs\n' "$SERVICE_PORT"
printf '[service] Health: http://127.0.0.1:%s/health\n' "$SERVICE_PORT"
printf '[service] Логи и остановка: Compose --project-directory "%s" logs / down с тем же COMPOSE_PROJECT_NAME.\n' "$service_dir"

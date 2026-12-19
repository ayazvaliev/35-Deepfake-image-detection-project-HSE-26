# Deepfake Detector API

Каркас API для классификации лиц моделью ResNet-18 `ft_flip_1.0_42`. Модель и препроцессинг пока не подключены. `/models` и `/health` показывают `model_ready=false` или `ready=false`. После авторизации и проверки файла `/forward` возвращает 503, пока модель недоступна.

## Docker Compose

Команды выполняются из `service/`. Они создают локальный `.env` с отдельными секретами для JWT и PostgreSQL.

```bash
umask 077
sed '/^JWT_SECRET=/d; /^POSTGRES_PASSWORD=/d' .env.example > .env
printf '\nJWT_SECRET=%s\nPOSTGRES_PASSWORD=%s\n' "$(openssl rand -hex 32)" "$(openssl rand -hex 24)" >> .env
docker compose up --build -d
```

Compose запускает PostgreSQL, применяет миграции Alembic и поднимает API на `127.0.0.1:8000`. Swagger доступен по адресу [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Для остановки используйте `docker compose down`.

```bash
curl -fsS http://127.0.0.1:8000/info
curl -fsS -X POST http://127.0.0.1:8000/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"username":"demo","password":"demo-password-123"}'
curl -fsS -X POST http://127.0.0.1:8000/auth/token \
  -d 'username=demo&password=demo-password-123'
```

Подставьте полученный `access_token` в запросы истории и предсказаний.

```bash
curl -sS http://127.0.0.1:8000/history -H "Authorization: Bearer $ACCESS_TOKEN"
curl -sS http://127.0.0.1:8000/forward \
  -H "Authorization: Bearer $ACCESS_TOKEN" -F 'file=@face.jpg'
```

## Запуск без Docker

По умолчанию используется локальная SQLite. Для проверки авторизации задайте `JWT_SECRET` в `.env` или экспортируйте его из окружения.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
alembic upgrade head
uvicorn app.main:app
```

Проверки из `service/`.

```bash
pytest
ruff check .
mypy app
```

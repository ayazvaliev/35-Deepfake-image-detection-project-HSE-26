# Авторизация и тесты

`POST /auth/register` принимает JSON с `username` и `password`. Пароли хешируются Argon2. `POST /auth/token` принимает те же поля как форму и выдаёт JWT в поле `access_token`. `GET /auth/me` возвращает текущего пользователя без пароля и хеша.

```bash
curl -fsS -X POST http://127.0.0.1:8000/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"username":"demo","password":"demo-password-123"}'
curl -fsS -X POST http://127.0.0.1:8000/auth/token \
  -d 'username=demo&password=demo-password-123'
curl -fsS http://127.0.0.1:8000/auth/me \
  -H "Authorization: Bearer $ACCESS_TOKEN"
```

Задайте `JWT_SECRET` длиной от 32 символов через окружение или локальный `.env`. Срок действия задаёт `JWT_TTL_MINUTES`, по умолчанию 60 минут. `get_current_user` проверяет подпись HS256 и срок действия, затем загружает пользователя из БД и сверяет привязку токена к учётной записи. Недействительные токены дают `401` с `WWW-Authenticate: Bearer`. После смены пароля или пересоздания аккаунта старые токены недействительны – войдите заново.

JWT требуется для `/forward`, всех операций истории, `/stats` и `/auth/me`. `/info`, `/health`, `/models` и Swagger доступны без входа. В Swagger используйте кнопку **Authorize**.

Тесты запускаются из `service/` командой `pytest` после установки зависимостей из [инструкции запуска](../../README.md). TestClient гоняет API с временной SQLite и миграциями Alembic. Проверяются токены, разделение истории пользователей и сценарий запроса с изображением. Тесты CPU-предобработки используют локальные зависимости PyTorch.

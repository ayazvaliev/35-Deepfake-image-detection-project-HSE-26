# История и статистика

Запись создаётся при успешном [POST /forward](../models/README.md), включая результат `insufficient`. История хранится в PostgreSQL в Compose или в SQLite при обычном запуске. За схему отвечают миграции Alembic. Каждый запрос ниже требует [Bearer-токен](../auth/README.md) и работает с записями его владельца.

| Маршрут | Действие |
| --- | --- |
| `GET /history` | Список, от новых записей к старым |
| `GET /history/{id}` | Прочитать одну запись |
| `PATCH /history/{id}` | Изменить `note` длиной до 1000 символов. `null` очищает заметку |
| `DELETE /history/{id}` | Удалить одну запись. Ответ `204` |
| `DELETE /history` | Удалить всю свою историю, вернуть число удалённых записей |
| `GET /stats` | Счётчики по состояниям и p50, p90, p95 задержки в миллисекундах |

В списке `limit` от 1 до 100 (по умолчанию 20), `offset` от 0. `total` учитывает фильтры и считается до пагинации. Можно сочетать `state`, `model_version`, `created_from` включительно и `created_before` исключительно. Для времени передавайте ISO 8601 с часовым поясом, например `2026-12-19T00:00:00Z`. Статистика принимает те же фильтры без пагинации. При пустом результате квантили равны `null`.

```bash
curl -fsS 'http://127.0.0.1:8000/history?state=detected&limit=10&offset=0' \
  -H "Authorization: Bearer $ACCESS_TOKEN"
curl -fsS -X PATCH http://127.0.0.1:8000/history/1 \
  -H "Authorization: Bearer $ACCESS_TOKEN" -H 'Content-Type: application/json' \
  -d '{"note":"Проверить оригинал"}'
curl -fsS http://127.0.0.1:8000/stats -H "Authorization: Bearer $ACCESS_TOKEN"
```

Скор, порог, версия и рамка сохраняются как результат исходного запроса. Для отсутствующей или чужой записи API возвращает `404`.

[Запуск сервиса](../../README.md)

# Deepfake Detector API

API для классификации лиц моделью ResNet-18 `ft_flip_1.0_42`. Модель загружается один раз при старте и работает на CPU. `GET /models` и `GET /health` показывают готовность модели. Каждый результат `POST /forward` сохраняется в истории пользователя.

## Как проходит запрос

Пользователь входит через `/auth/token` и отправляет изображение в `/forward`. Сервис выбирает модель из реестра, готовит кроп, вычисляет скор и сохраняет предсказание для владельца токена. История доступна с фильтрами и пагинацией. Swagger на `/docs` показывает схемы запросов и ответов.

- [Модели и инференс](docs/models/README.md)
- [История и статистика](docs/history/README.md)
- [JWT и тесты](docs/auth/README.md)

## Предобработка

1. Принимаем JPEG, PNG и WebP. Читаем заголовок, проверяем размер и декодируем фото через OpenCV в RGB uint8. Для входа действуют ограничения в 10 МиБ по умолчанию и 25 мегапикселей.
2. Для обычного фото YuNet ищет лица с порогом 0.9 на исходном масштабе детектора и на копии с длинной стороной 320 px для крупных кадров. Если длинная сторона фото больше 1600 px, ограничиваем размер входа детектора и пересчитываем рамки в координаты оригинала. Выбираем самое крупное подходящее лицо и кропаем из оригинала. Если лицо не найдено или его видимая сторона меньше 32 px, возвращаем `insufficient` без скора. Рамку возвращаем в пикселях декодированного фото.
3. Вырезаем квадрат вокруг центра рамки. Сторона ограничена `1.3 × max(w, h)` и расстоянием до границ снимка. Серый паддинг не нужен. Ресайзим кроп до 256×256 через `INTER_AREA` при уменьшении и `INTER_CUBIC` при увеличении. При `precropped=true` берём готовый кроп как вход для следующего шага.
4. Как при валидации ResNet, уменьшаем или увеличиваем RGB-вход до 224×224 той же интерполяцией OpenCV, переводим в `float32` и делим на 255. Для каналов RGB вычитаем средние ImageNet `[0.485, 0.456, 0.406]` и делим на стандартные отклонения `[0.229, 0.224, 0.225]`. Модель получает тензор `1×3×224×224`. Аугментации (flip и др.) применялись только при обучении; на инференсе предобработка детерминированная, как на валидации.
5. Сигмоида одного логита даёт скор fake. При `score > 0.140221` возвращаем `detected`, иначе `not_detected`. Порог – 99-й процентиль оценок настоящих кропов valid 140k после этой же предобработки, FPR около 1%. Порог ЧП3 0.962291 подбирался на целых кадрах и на кропах пропускает больше половины фейков. Порог можно задать через `MODEL_THRESHOLD`.

## Docker Compose

Команды выполняются из `service/`. Они создают локальный `.env` с отдельными секретами для JWT и PostgreSQL. `download_models.py` требует Python 3.11 или новее. `umask 077` действует только внутри скобок и не остаётся в терминале.

```bash
python3 download_models.py
(umask 077
 sed '/^JWT_SECRET=/d; /^POSTGRES_PASSWORD=/d' .env.example > .env
 printf '\nJWT_SECRET=%s\nPOSTGRES_PASSWORD=%s\n' "$(openssl rand -hex 32)" "$(openssl rand -hex 24)" >> .env)
docker compose up --build -d
```

Если `.env` создан до 24.12, замените в нём `MODEL_THRESHOLD` на `0.140221`.

При запуске без Docker по умолчанию используется SQLite. В Compose база отдельным контейнером - PostgreSQL. Compose применяет миграции Alembic и поднимает API на `127.0.0.1:8000`. Swagger доступен по адресу [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Для остановки используйте `docker compose down`, для сброса базы - `docker compose down -v`. Файлы из `artifacts/` доступны контейнеру для чтения. Они проверяются по SHA256 при скачивании. Для доступа из контейнера публичные файлы в `artifacts/` должны быть читаемы пользователем контейнера.

```bash
curl -fsS http://127.0.0.1:8000/info
curl -fsS -X POST http://127.0.0.1:8000/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"username":"demo","password":"demo-password-123"}'
curl -fsS -X POST http://127.0.0.1:8000/auth/token \
  -d 'username=demo&password=demo-password-123'
```

Сохраните `access_token` в переменную и используйте её в запросах истории и предсказаний.

```bash
ACCESS_TOKEN=$(curl -fsS -X POST http://127.0.0.1:8000/auth/token \
  -d 'username=demo&password=demo-password-123' \
  | python3 -c 'import json, sys; print(json.load(sys.stdin)["access_token"])')
curl -sS http://127.0.0.1:8000/history -H "Authorization: Bearer $ACCESS_TOKEN"
curl -sS http://127.0.0.1:8000/forward \
  -H "Authorization: Bearer $ACCESS_TOKEN" -F 'file=@face.jpg'
```

Для PNG из тестовых паков явно передайте `precropped=true`.

```bash
curl -fsS http://127.0.0.1:8000/forward \
  -H "Authorization: Bearer $ACCESS_TOKEN" -F 'file=@crop.png' -F 'precropped=true'
```

## Запуск без Docker

По умолчанию используется локальная SQLite. Для проверки авторизации задайте `JWT_SECRET` в `.env` или экспортируйте его из окружения. На macOS колёс `+cpu` нет: вместо первой команды `pip install` поставьте `torch==2.10.0 torchvision==0.25.0` с PyPI.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch==2.10.0+cpu torchvision==0.25.0+cpu
pip install -e '.[dev,inference]'
python download_models.py
export MODEL_WEIGHTS_PATH=artifacts/ft_flip_1.0_42.pt
export YUNET_MODEL_PATH=artifacts/face_detection_yunet_2023mar.onnx
export PYTHONPATH=..
alembic upgrade head
uvicorn app.main:app
```

Проверки из `service/`.

```bash
pytest
ruff check .
mypy app
```

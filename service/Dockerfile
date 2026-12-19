FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

RUN groupadd --system app && useradd --system --gid app --home-dir /app app
COPY service/pyproject.toml ./
COPY service/app ./app
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch==2.10.0+cpu torchvision==0.25.0+cpu \
    && pip install --no-cache-dir '.[inference]'

COPY service/alembic.ini ./
COPY service/migrations ./migrations
COPY src/preprocessing/__init__.py src/preprocessing/face_geometry.py src/preprocessing/yunet.py ./src/preprocessing/

USER app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

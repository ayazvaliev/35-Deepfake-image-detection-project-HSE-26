from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import inspect, select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

from app.api.routes import auth
from app.api.routes import history as history_routes
from app.core.config import Settings, get_settings
from app.db.base import Base
from app.db.models import Prediction, PredictionState
from app.db.session import Database
from app.services import history

SECRET = "history-test-secret-with-at-least-32-characters"
BASE_TIME = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


@dataclass
class HistoryClient:
    client: TestClient
    database: Database
    alice: int
    bob: int
    alice_headers: dict[str, str]
    bob_headers: dict[str, str]


def migration_config() -> Config:
    return Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))


@pytest.fixture
def history_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[HistoryClient]:
    url = f"sqlite:///{tmp_path / 'history.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    database = Database(url)
    command.upgrade(migration_config(), "head")
    app = FastAPI()
    app.state.settings = Settings(database_url=url, jwt_secret=SecretStr(SECRET))
    app.state.database = database
    app.include_router(auth.router)
    app.include_router(history_routes.router)
    try:
        with TestClient(app) as client:
            users = []
            headers = []
            for name in ("alice", "bob"):
                response = client.post("/auth/register", json={"username": name, "password": "test-password"})
                assert response.status_code == 201
                users.append(response.json()["id"])
                token = client.post("/auth/token", data={"username": name, "password": "test-password"})
                assert token.status_code == 200
                headers.append({"Authorization": f"Bearer {token.json()['access_token']}"})
            yield HistoryClient(client, database, users[0], users[1], headers[0], headers[1])
    finally:
        database.dispose()
        get_settings.cache_clear()


def seed(
    fixture: HistoryClient,
    user_id: int,
    *,
    created_at: datetime = BASE_TIME,
    state: PredictionState = PredictionState.DETECTED,
    version: str = "v1",
    latency: float = 10.0,
    seconds_only: bool = False,
) -> int:
    with fixture.database.session_factory() as db:
        row = Prediction(
            user_id=user_id,
            filename="original.png",
            created_at=created_at.astimezone(timezone.utc).replace(tzinfo=None),
            state=state,
            probability=0.75,
            threshold=0.5,
            model_version=version,
            face_x=2,
            face_y=3,
            face_w=40,
            face_h=50,
            latency_ms=latency,
        )
        db.add(row)
        db.commit()
        prediction_id = row.id
        if seconds_only:
            db.execute(
                text("UPDATE predictions SET created_at=:value WHERE id=:id"),
                {"value": created_at.strftime("%Y-%m-%d %H:%M:%S"), "id": prediction_id},
            )
            db.commit()
        return prediction_id


def test_note_update_and_explicit_null_preserve_prediction(history_client: HistoryClient) -> None:
    fixture = history_client
    prediction_id = seed(fixture, fixture.alice)
    path = f"/history/{prediction_id}"
    original = fixture.client.get(path, headers=fixture.alice_headers).json()
    assert original["note"] is None
    response = fixture.client.patch(
        path, headers=fixture.alice_headers, json={"note": "Проверить ещё раз" + chr(10) + "OK"}
    )
    assert response.status_code == 200
    updated = response.json()
    assert updated["note"] == "Проверить ещё раз" + chr(10) + "OK"
    assert {key: value for key, value in updated.items() if key != "note"} == {
        key: value for key, value in original.items() if key != "note"
    }
    assert fixture.client.get(path, headers=fixture.alice_headers).json() == updated
    cleared = fixture.client.patch(path, headers=fixture.alice_headers, json={"note": None})
    assert cleared.status_code == 200
    assert cleared.json() == original
    assert fixture.client.patch(path, headers=fixture.alice_headers, json={"note": ""}).json()["note"] == ""


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"filename": "other.png"},
        {"probability": 0.1},
        {"note": "ok", "model_version": "v2"},
        {"note": "x" * 1001},
    ],
)
def test_patch_rejects_missing_note_immutable_fields_and_oversized_note(
    history_client: HistoryClient, payload: dict[str, object]
) -> None:
    fixture = history_client
    prediction_id = seed(fixture, fixture.alice)
    response = fixture.client.patch(f"/history/{prediction_id}", headers=fixture.alice_headers, json=payload)
    assert response.status_code == 422
    assert (
        fixture.client.get(f"/history/{prediction_id}", headers=fixture.alice_headers).json()["note"] is None
    )


def test_item_access_is_user_scoped_and_delete_is_204(history_client: HistoryClient) -> None:
    fixture = history_client
    alice_id = seed(fixture, fixture.alice)
    bob_id = seed(fixture, fixture.bob)
    path = f"/history/{alice_id}"
    assert fixture.client.patch(path, json={"note": "unauthorized"}).status_code == 401
    assert fixture.client.delete(path).status_code == 401
    assert fixture.client.get(path, headers=fixture.bob_headers).status_code == 404
    assert fixture.client.patch(path, headers=fixture.bob_headers, json={"note": "other"}).status_code == 404
    assert fixture.client.delete(path, headers=fixture.bob_headers).status_code == 404
    response = fixture.client.delete(path, headers=fixture.alice_headers)
    assert response.status_code == 204
    assert response.content == b""
    assert fixture.client.delete(path, headers=fixture.alice_headers).status_code == 404
    assert (
        fixture.client.patch(path, headers=fixture.alice_headers, json={"note": "missing"}).status_code == 404
    )
    assert fixture.client.get(f"/history/{bob_id}", headers=fixture.bob_headers).status_code == 200
    assert fixture.client.get("/stats", headers=fixture.alice_headers).json()["total"] == 0


def test_time_window_is_inclusive_exclusive_with_microseconds_and_sqlite_seconds(
    history_client: HistoryClient,
) -> None:
    fixture = history_client
    at_seconds = seed(fixture, fixture.alice, seconds_only=True)
    at_fraction = seed(fixture, fixture.alice)
    after_microsecond = seed(fixture, fixture.alice, created_at=BASE_TIME + timedelta(microseconds=1))
    after_second = seed(fixture, fixture.alice, created_at=BASE_TIME + timedelta(seconds=1))
    params = {
        "created_from": BASE_TIME.isoformat(),
        "created_before": (BASE_TIME + timedelta(microseconds=1)).isoformat(),
    }
    response = fixture.client.get("/history", headers=fixture.alice_headers, params=params)
    assert response.status_code == 200
    assert [row["id"] for row in response.json()["items"]] == [at_fraction, at_seconds]
    params = {
        "created_from": (BASE_TIME + timedelta(microseconds=1)).isoformat(),
        "created_before": (BASE_TIME + timedelta(seconds=1)).isoformat(),
    }
    response = fixture.client.get("/history", headers=fixture.alice_headers, params=params)
    assert [row["id"] for row in response.json()["items"]] == [after_microsecond]
    assert after_second not in [row["id"] for row in response.json()["items"]]
    offset_time = BASE_TIME.astimezone(timezone(timedelta(hours=3))).isoformat()
    response = fixture.client.get(
        "/history",
        headers=fixture.alice_headers,
        params={
            "created_from": offset_time,
            "created_before": (BASE_TIME + timedelta(microseconds=1)).isoformat(),
        },
    )
    assert [row["id"] for row in response.json()["items"]] == [at_fraction, at_seconds]


def test_server_default_timestamp_is_included_at_exact_start(history_client: HistoryClient) -> None:
    fixture = history_client
    prediction_id = seed(fixture, fixture.alice)
    with fixture.database.session_factory() as db:
        db.execute(
            text("UPDATE predictions SET created_at=CURRENT_TIMESTAMP WHERE id=:id"), {"id": prediction_id}
        )
        db.commit()
        raw_time = db.scalar(text("SELECT created_at FROM predictions WHERE id=:id"), {"id": prediction_id})
    boundary = datetime.fromisoformat(raw_time).replace(tzinfo=timezone.utc)
    response_time = fixture.client.get(f"/history/{prediction_id}", headers=fixture.alice_headers).json()[
        "created_at"
    ]
    assert datetime.fromisoformat(response_time).utcoffset() == timedelta(0)
    params = {
        "created_from": response_time,
        "created_before": (boundary + timedelta(microseconds=1)).isoformat(),
    }
    response = fixture.client.get("/history", headers=fixture.alice_headers, params=params)
    assert [row["id"] for row in response.json()["items"]] == [prediction_id]


def test_state_version_time_filters_pagination_and_stats_agree(history_client: HistoryClient) -> None:
    fixture = history_client
    ids = [seed(fixture, fixture.alice, latency=value) for value in (2, 10, 20)]
    seed(fixture, fixture.alice, version="v2")
    seed(fixture, fixture.alice, state=PredictionState.NOT_DETECTED)
    seed(fixture, fixture.alice, created_at=BASE_TIME - timedelta(seconds=1))
    seed(fixture, fixture.bob)
    params = {
        "state": "detected",
        "model_version": "v1",
        "created_from": BASE_TIME.isoformat(),
        "created_before": (BASE_TIME + timedelta(seconds=1)).isoformat(),
    }
    page = fixture.client.get(
        "/history", headers=fixture.alice_headers, params={**params, "limit": 1, "offset": 1}
    ).json()
    assert page["total"] == 3
    assert [row["id"] for row in page["items"]] == [ids[1]]
    assert page["limit"] == 1 and page["offset"] == 1
    stats = fixture.client.get("/stats", headers=fixture.alice_headers, params=params).json()
    assert stats == {
        "total": 3,
        "detected": 3,
        "not_detected": 0,
        "insufficient": 0,
        "latency_ms": {"p50": 10, "p90": 18, "p95": 19},
    }
    assert fixture.client.get("/history", headers=fixture.alice_headers).json()["limit"] == 20
    assert fixture.client.delete("/history", headers=fixture.alice_headers).json() == {"deleted": 6}
    assert fixture.client.get("/history", headers=fixture.bob_headers).json()["total"] == 1


@pytest.mark.parametrize(
    "params",
    [
        {"created_from": "2026-01-02T03:04:05"},
        {"created_before": "invalid"},
        {"created_from": "2026-01-02T03:04:06Z", "created_before": "2026-01-02T03:04:05Z"},
        {"created_from": "2026-01-02T03:04:05Z", "created_before": "2026-01-02T03:04:05Z"},
    ],
)
def test_invalid_time_windows_return_422(history_client: HistoryClient, params: dict[str, str]) -> None:
    for path in ("/history", "/stats"):
        assert (
            history_client.client.get(path, headers=history_client.alice_headers, params=params).status_code
            == 422
        )


def test_postgresql_time_filters_use_native_timestamp_and_utc_bound() -> None:
    session = Mock(spec=Session)
    session.get_bind.return_value.dialect = postgresql.dialect()
    value = BASE_TIME.astimezone(timezone(timedelta(hours=3)))
    for before, operator in [(False, ">="), (True, "<")]:
        query = select(Prediction.id).where(history._time_condition(session, value, before=before))
        compiled = query.compile(dialect=postgresql.dialect())
        assert f"predictions.created_at {operator}" in str(compiled)
        assert "substr" not in str(compiled) and "instr" not in str(compiled)
        assert list(compiled.params.values()) == [BASE_TIME]


def test_note_migration_preserves_existing_rows_and_matches_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = f"sqlite:///{tmp_path / 'migration.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    database = Database(url)
    config = migration_config()
    try:
        command.upgrade(config, "20261219_0001")
        with database.engine.begin() as connection:
            connection.execute(text("INSERT INTO users (username,hashed_password) VALUES ('old','hash')"))
            connection.execute(
                text(
                    "INSERT INTO predictions (user_id,filename,state,probability,threshold,model_version,latency_ms) VALUES (1,'old.png','detected',0.75,0.5,'old-model',3)"
                )
            )
        command.upgrade(config, "head")
        with database.session_factory() as db:
            row = db.get(Prediction, 1)
            assert row is not None
            assert row.note is None
            assert row.filename == "old.png" and row.probability == 0.75 and row.model_version == "old-model"
        with database.engine.connect() as connection:
            assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []
        command.downgrade(config, "20261219_0001")
        assert "note" not in {
            column["name"] for column in inspect(database.engine).get_columns("predictions")
        }
        command.upgrade(config, "head")
        assert "note" in {column["name"] for column in inspect(database.engine).get_columns("predictions")}
    finally:
        database.dispose()
        get_settings.cache_clear()

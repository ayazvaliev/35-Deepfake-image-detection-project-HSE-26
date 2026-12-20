from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import SecretStr

from app.core.config import Settings, get_settings
from app.main import create_app
from app.schemas.api import FaceBox
from app.services.inference import InferenceResult

PASSWORD = "example-test-password"
SECRET = "service-test-secret-with-at-least-32-characters"


class FixturePredictor:
    def predict(self, image: Image.Image, *, precropped: bool = False) -> InferenceResult:
        assert image.mode == "RGB"
        assert image.size == (32, 32)
        return InferenceResult(probability=0.98, face=FaceBox(x=2, y=3, w=15, h=16))


def make_png() -> bytes:
    stream = BytesIO()
    Image.new("RGB", (32, 32), "white").save(stream, "PNG")
    return stream.getvalue()


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    url = f"sqlite:///{tmp_path / 'service.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    get_settings.cache_clear()
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    try:
        command.upgrade(config, "head")
        yield Settings(
            database_url=url,
            jwt_secret=SecretStr(SECRET),
            model_threshold=0.962291,
            model_weights_path=None,
            yunet_model_path=None,
        )
    finally:
        get_settings.cache_clear()


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings, FixturePredictor())) as test_client:
        yield test_client


def signup(client: TestClient, username: str = "alice") -> dict[str, str]:
    user = client.post("/auth/register", json={"username": username, "password": PASSWORD})
    assert user.status_code == 201, user.text
    assert "hashed_password" not in user.json()
    token = client.post("/auth/token", data={"username": username, "password": PASSWORD})
    assert token.status_code == 200, token.text
    assert token.json()["token_type"] == "bearer"
    return {"Authorization": f"Bearer {token.json()['access_token']}"}


def test_info_health_and_openapi(client: TestClient) -> None:
    response = client.get("/info")
    assert response.status_code == 200
    assert response.json()["model_architecture"] == "ResNet-18"
    assert client.get("/health").json() == {"status": "ok", "database_ready": True, "model_ready": True}
    spec = client.get("/openapi.json").json()
    assert "multipart/form-data" in spec["paths"]["/forward"]["post"]["requestBody"]["content"]
    assert spec["paths"]["/history"]["delete"]["security"]
    assert client.get("/docs").status_code == 200


def test_bad_input_and_required_token(client: TestClient) -> None:
    assert client.delete("/history").status_code == 401
    invalid_token = client.get("/history", headers={"Authorization": "Bearer invalid"})
    assert invalid_token.status_code == 401
    assert invalid_token.headers["www-authenticate"] == "Bearer"
    auth = signup(client)
    assert client.post("/forward", headers=auth).status_code == 422
    assert client.get("/history?limit=0", headers=auth).status_code == 422
    invalid_file = client.post("/forward", headers=auth, files={"file": ("sample.png", b"bad", "image/png")})
    assert invalid_file.status_code == 400
    assert client.post("/auth/token", data={"username": "alice", "password": "wrong"}).status_code == 401


def test_prediction_history_filters_stats_and_user_isolation(client: TestClient) -> None:
    alice = signup(client)
    bob = signup(client, "bob")
    payload = {"file": ("face.png", make_png(), "image/png")}
    result = client.post("/forward", headers=alice, files=payload)
    assert result.status_code == 200, result.text
    prediction = result.json()
    assert prediction["state"] == "detected"
    assert prediction["probability"] == 0.98
    assert prediction["face"] == {"x": 2, "y": 3, "w": 15, "h": 16}
    path = f"/history/{prediction['id']}"
    assert client.get(path, headers=alice).json() == prediction
    assert client.get(path, headers=bob).status_code == 404
    assert client.get("/history?limit=1&state=detected", headers=alice).json()["items"] == [prediction]
    assert client.get("/history?state=insufficient", headers=alice).json()["total"] == 0
    assert client.get("/history?offset=1", headers=alice).json()["items"] == []
    stats = client.get("/stats", headers=alice).json()
    assert stats["total"] == stats["detected"] == 1
    assert stats["latency_ms"]["p95"] == prediction["latency_ms"]
    assert client.delete("/history", headers=bob).json() == {"deleted": 0}
    assert client.delete("/history", headers=alice).json() == {"deleted": 1}
    assert client.get(path, headers=alice).status_code == 404


def test_unconfigured_model_returns_503_without_creating_history(settings: Settings) -> None:
    with TestClient(create_app(settings)) as client:
        auth = signup(client)
        assert not client.get("/health").json()["model_ready"]
        assert not client.get("/models").json()[0]["ready"]
        response = client.post(
            "/forward", headers=auth, files={"file": ("face.png", make_png(), "image/png")}
        )
        assert response.status_code == 503
        assert client.get("/history", headers=auth).json()["total"] == 0

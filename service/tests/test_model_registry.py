from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from test_api import make_png, signup
from test_api import settings as settings

from app.core.config import Settings
from app.main import create_app
from app.services.inference import InferenceResult
from app.services.registry import ModelEntry, ModelRegistry


class ConstantPredictor:
    def __init__(self, probability: float) -> None:
        self.probability = probability
        self.calls: list[bool] = []

    def predict(self, image: Image.Image, *, precropped: bool = False) -> InferenceResult:
        assert image.mode == "RGB"
        self.calls.append(precropped)
        return InferenceResult(probability=self.probability)


@pytest.fixture
def model_registry() -> ModelRegistry:
    return ModelRegistry(
        {
            "fixture_alternative": ModelEntry(ConstantPredictor(0.6), 0.8, "Fixture alternative"),
            "fixture_offline": ModelEntry(None, 0.7, "Fixture unavailable"),
            "fixture_default": ModelEntry(ConstantPredictor(0.6), 0.5, "Fixture default"),
        },
        default_version="fixture_default",
    )


@pytest.fixture
def registry_client(settings: Settings, model_registry: ModelRegistry) -> Iterator[TestClient]:
    with TestClient(create_app(settings, registry=model_registry)) as client:
        yield client


def test_models_and_info_describe_registry_default(registry_client: TestClient) -> None:
    models = registry_client.get("/models").json()
    assert [row["version"] for row in models] == ["fixture_default", "fixture_alternative", "fixture_offline"]
    assert all(set(row) == {"version", "architecture", "threshold", "ready"} for row in models)
    assert models[0] == {
        "version": "fixture_default",
        "architecture": "Fixture default",
        "threshold": 0.5,
        "ready": True,
    }
    assert models[2]["ready"] is False
    info = registry_client.get("/info").json()
    assert info["model_version"] == "fixture_default"
    assert info["model_architecture"] == "Fixture default"
    assert registry_client.get("/health").json() == {
        "status": "ok",
        "database_ready": True,
        "model_ready": True,
    }


def test_forward_uses_selected_model_threshold_and_persists_version(
    registry_client: TestClient, model_registry: ModelRegistry
) -> None:
    auth = signup(registry_client)
    payload = {"file": ("face.png", make_png(), "image/png")}
    default = registry_client.post("/forward", headers=auth, files=payload)
    assert default.status_code == 200, default.text
    assert default.json()["model_version"] == "fixture_default"
    assert default.json()["threshold"] == 0.5 and default.json()["state"] == "detected"
    alternative = registry_client.post(
        "/forward",
        headers=auth,
        files=payload,
        data={"model_version": "fixture_alternative", "precropped": "true"},
    )
    assert alternative.status_code == 200, alternative.text
    record = alternative.json()
    assert record["model_version"] == "fixture_alternative"
    assert record["threshold"] == 0.8 and record["state"] == "not_detected"
    assert record["probability"] == default.json()["probability"] == 0.6
    selected = model_registry.resolve("fixture_alternative")
    assert selected is not None and isinstance(selected[1].predictor, ConstantPredictor)
    assert selected[1].predictor.calls == [True]
    saved = registry_client.get(f"/history/{record['id']}", headers=auth)
    assert saved.status_code == 200 and saved.json() == record
    filtered = registry_client.get("/history?model_version=fixture_alternative", headers=auth).json()
    assert filtered["total"] == 1 and filtered["items"] == [record]


def test_unknown_and_unavailable_models_do_not_write_history(registry_client: TestClient) -> None:
    auth = signup(registry_client)
    payload = {"file": ("face.png", make_png(), "image/png")}
    unknown = registry_client.post(
        "/forward", headers=auth, files=payload, data={"model_version": "not_registered"}
    )
    unavailable = registry_client.post(
        "/forward", headers=auth, files=payload, data={"model_version": "fixture_offline"}
    )
    assert unknown.status_code == 404
    assert unavailable.status_code == 503
    assert registry_client.get("/history", headers=auth).json()["total"] == 0


def test_configured_single_unavailable_model_keeps_default_contract(settings: Settings) -> None:
    with TestClient(create_app(settings)) as client:
        models = client.get("/models").json()
        assert models == [
            {
                "version": settings.model_version,
                "architecture": "ResNet-18",
                "threshold": settings.model_threshold,
                "ready": False,
            }
        ]
        assert client.get("/info").json()["model_version"] == settings.model_version
        assert client.get("/health").json() == {"status": "ok", "database_ready": True, "model_ready": False}
        auth = signup(client)
        response = client.post(
            "/forward", headers=auth, files={"file": ("face.png", make_png(), "image/png")}
        )
        assert response.status_code == 503


def test_programmatic_registration_preserves_existing_entries() -> None:
    predictor = ConstantPredictor(0.5)
    registry = ModelRegistry({"default": ModelEntry(predictor, 0.5)}, default_version="default")
    registry.register("additional", ModelEntry(None, 0.9, "Fixture offline"))
    assert [version for version, _ in registry.items()] == ["default", "additional"]
    assert registry.resolve() == ("default", registry.default)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("default", ModelEntry(None, 0.1))
    assert registry.default.predictor is predictor and registry.default.threshold == 0.5
    with pytest.raises(ValueError, match="default model"):
        ModelRegistry({}, default_version="missing")
    with pytest.raises(ValueError, match="finite"):
        ModelEntry(None, float("nan"))

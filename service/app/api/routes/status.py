from fastapi import APIRouter, Response
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.api.dependencies import DbSession
from app.schemas.api import HealthResponse, InfoResponse, ModelResponse
from app.services.registry import ModelRegistryDep

router = APIRouter(tags=["service"])


@router.get("/info", response_model=InfoResponse)
def info(registry: ModelRegistryDep) -> InfoResponse:
    return InfoResponse(
        name="Deepfake image detector",
        description="Classifies facial images as real or manipulated",
        model_architecture=registry.default.architecture,
        model_version=registry.default_version,
        input="JPEG, PNG or WebP image",
    )


@router.get("/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
def health(registry: ModelRegistryDep, response: Response, db: DbSession) -> HealthResponse:
    model_ready = registry.default.predictor is not None
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        response.status_code = 503
        return HealthResponse(status="degraded", database_ready=False, model_ready=model_ready)
    return HealthResponse(status="ok", database_ready=True, model_ready=model_ready)


@router.get("/models", response_model=list[ModelResponse])
def models(registry: ModelRegistryDep) -> list[ModelResponse]:
    return [
        ModelResponse(
            version=version,
            architecture=entry.architecture,
            threshold=entry.threshold,
            ready=entry.predictor is not None,
        )
        for version, entry in registry.items()
    ]

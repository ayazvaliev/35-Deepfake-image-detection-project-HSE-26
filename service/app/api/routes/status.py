from fastapi import APIRouter, Request, Response
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.api.dependencies import DbSession, SettingsDep
from app.schemas.api import HealthResponse, InfoResponse, ModelResponse

router = APIRouter(tags=["service"])


@router.get("/info", response_model=InfoResponse)
def info() -> InfoResponse:
    return InfoResponse(
        name="Deepfake image detector",
        description="Classifies facial images as real or manipulated",
        model_architecture="ResNet-18",
        input="JPEG, PNG or WebP image",
    )


@router.get("/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
def health(request: Request, response: Response, db: DbSession) -> HealthResponse:
    model_ready = request.app.state.predictor is not None
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        response.status_code = 503
        return HealthResponse(status="degraded", database_ready=False, model_ready=model_ready)
    return HealthResponse(status="ok", database_ready=True, model_ready=model_ready)


@router.get("/models", response_model=list[ModelResponse])
def models(request: Request, settings: SettingsDep) -> list[ModelResponse]:
    return [
        ModelResponse(
            version=settings.model_version,
            architecture="ResNet-18",
            threshold=settings.model_threshold,
            ready=request.app.state.predictor is not None,
        )
    ]

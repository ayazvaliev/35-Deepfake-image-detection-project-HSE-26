from pathlib import PurePosixPath
from time import perf_counter
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.api.dependencies import CurrentUser, DbSession, SettingsDep
from app.db.models import Prediction, PredictionState
from app.schemas.api import ErrorResponse, PredictionResponse
from app.services import history
from app.services.inference import ImageInputError, decode_image
from app.services.registry import ModelRegistryDep

router = APIRouter(
    tags=["predictions"], responses={401: {"model": ErrorResponse}, 503: {"model": ErrorResponse}}
)


@router.post(
    "/forward",
    response_model=PredictionResponse,
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
def forward(
    file: Annotated[UploadFile, File(description="JPEG, PNG or WebP image")],
    user: CurrentUser,
    db: DbSession,
    settings: SettingsDep,
    registry: ModelRegistryDep,
    precropped: Annotated[bool, Form(description="Image already contains a prepared face crop")] = False,
    model_version: Annotated[str | None, Form(min_length=1, max_length=100)] = None,
) -> PredictionResponse:
    started = perf_counter()
    selected = registry.resolve(model_version)
    if selected is None:
        raise HTTPException(404, "Model version not found")
    version, entry = selected
    predictor = entry.predictor
    if predictor is None:
        raise HTTPException(503, "The prediction model is unavailable")
    data = file.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(400, "The image exceeds the upload size limit")
    try:
        image = decode_image(data)
    except ImageInputError as error:
        raise HTTPException(400, str(error)) from error
    result = predictor.predict(image, precropped=precropped)
    probability = result.probability
    if probability is None:
        state = PredictionState.INSUFFICIENT
    elif probability > entry.threshold:
        state = PredictionState.DETECTED
    else:
        state = PredictionState.NOT_DETECTED
    face = result.face
    name = PurePosixPath((file.filename or "").replace(chr(92), "/")).name[:255] or "image"
    row = Prediction(
        user_id=user.id,
        filename=name,
        state=state,
        probability=probability,
        threshold=entry.threshold,
        model_version=version,
        face_x=face.x if face else None,
        face_y=face.y if face else None,
        face_w=face.w if face else None,
        face_h=face.h if face else None,
        latency_ms=(perf_counter() - started) * 1000,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return history.prediction_response(row)

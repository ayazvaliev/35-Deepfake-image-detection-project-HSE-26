from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query, Response
from fastapi.exceptions import RequestValidationError
from pydantic import AwareDatetime

from app.api.dependencies import CurrentUser, DbSession
from app.db.models import PredictionState
from app.schemas.api import DeletedResponse, ErrorResponse, HistoryResponse, PredictionResponse, StatsResponse
from app.schemas.history import PredictionNoteUpdate
from app.services import history

router = APIRouter(tags=["history"], responses={401: {"model": ErrorResponse}})
CreatedFrom = Annotated[AwareDatetime | None, Query(description="Inclusive lower bound with timezone")]
CreatedBefore = Annotated[AwareDatetime | None, Query(description="Exclusive upper bound with timezone")]
ModelVersion = Annotated[str | None, Query(min_length=1, max_length=100)]


def validate_window(created_from: datetime | None, created_before: datetime | None) -> None:
    if created_from is not None and created_before is not None and created_from >= created_before:
        raise RequestValidationError(
            [
                {
                    "type": "value_error",
                    "loc": ("query", "created_before"),
                    "msg": "created_from must be earlier than created_before",
                    "input": created_before.isoformat(),
                }
            ]
        )


@router.get("/history", response_model=HistoryResponse)
def get_history(
    user: CurrentUser,
    db: DbSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    state: PredictionState | None = None,
    model_version: ModelVersion = None,
    created_from: CreatedFrom = None,
    created_before: CreatedBefore = None,
) -> HistoryResponse:
    validate_window(created_from, created_before)
    return history.list_history(
        db, user.id, limit, offset, state, model_version, created_from, created_before
    )


@router.get("/history/{id}", response_model=PredictionResponse, responses={404: {"model": ErrorResponse}})
def get_prediction(id: Annotated[int, Path(gt=0)], user: CurrentUser, db: DbSession) -> PredictionResponse:
    row = history.get_prediction(db, user.id, id)
    if row is None:
        raise HTTPException(404, "Prediction not found")
    return history.prediction_response(row)


@router.patch("/history/{id}", response_model=PredictionResponse, responses={404: {"model": ErrorResponse}})
def update_prediction(
    id: Annotated[int, Path(gt=0)], payload: PredictionNoteUpdate, user: CurrentUser, db: DbSession
) -> PredictionResponse:
    row = history.update_note(db, user.id, id, payload.note)
    if row is None:
        raise HTTPException(404, "Prediction not found")
    return history.prediction_response(row)


@router.delete("/history/{id}", status_code=204, responses={404: {"model": ErrorResponse}})
def delete_prediction(id: Annotated[int, Path(gt=0)], user: CurrentUser, db: DbSession) -> Response:
    if not history.delete_prediction(db, user.id, id):
        raise HTTPException(404, "Prediction not found")
    return Response(status_code=204)


@router.delete("/history", response_model=DeletedResponse)
def delete_history(user: CurrentUser, db: DbSession) -> DeletedResponse:
    return DeletedResponse(deleted=history.delete_history(db, user.id))


@router.get("/stats", response_model=StatsResponse)
def stats(
    user: CurrentUser,
    db: DbSession,
    state: PredictionState | None = None,
    model_version: ModelVersion = None,
    created_from: CreatedFrom = None,
    created_before: CreatedBefore = None,
) -> StatsResponse:
    validate_window(created_from, created_before)
    return history.prediction_stats(db, user.id, state, model_version, created_from, created_before)

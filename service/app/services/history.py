from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.db.models import Prediction, PredictionState
from app.schemas.api import FaceBox, HistoryResponse, LatencyQuantiles, PredictionResponse, StatsResponse


def prediction_response(row: Prediction) -> PredictionResponse:
    face = None
    if (
        row.face_x is not None
        and row.face_y is not None
        and row.face_w is not None
        and row.face_h is not None
    ):
        face = FaceBox(x=row.face_x, y=row.face_y, w=row.face_w, h=row.face_h)
    return PredictionResponse(
        id=row.id,
        created_at=row.created_at,
        filename=row.filename,
        state=row.state,
        probability=row.probability,
        threshold=row.threshold,
        model_version=row.model_version,
        face=face,
        latency_ms=row.latency_ms,
    )


def list_history(
    db: Session,
    user_id: int,
    limit: int,
    offset: int,
    state: PredictionState | None,
    model_version: str | None,
) -> HistoryResponse:
    query = select(Prediction).where(Prediction.user_id == user_id)
    if state is not None:
        query = query.where(Prediction.state == state)
    if model_version is not None:
        query = query.where(Prediction.model_version == model_version)
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = db.scalars(
        query.order_by(Prediction.created_at.desc(), Prediction.id.desc()).limit(limit).offset(offset)
    )
    return HistoryResponse(
        items=[prediction_response(row) for row in rows], total=total, limit=limit, offset=offset
    )


def get_prediction(db: Session, user_id: int, prediction_id: int) -> Prediction | None:
    return db.scalar(select(Prediction).where(Prediction.user_id == user_id, Prediction.id == prediction_id))


def delete_history(db: Session, user_id: int) -> int:
    result = db.connection().execute(delete(Prediction).where(Prediction.user_id == user_id))
    db.commit()
    return result.rowcount


def percentile(values: list[float], quantile: float) -> float:
    index = quantile * (len(values) - 1)
    left = int(index)
    right = min(left + 1, len(values) - 1)
    return values[left] + (values[right] - values[left]) * (index - left)


def prediction_stats(db: Session, user_id: int) -> StatsResponse:
    rows = db.execute(
        select(Prediction.state, Prediction.latency_ms)
        .where(Prediction.user_id == user_id)
        .order_by(Prediction.latency_ms)
    ).all()
    counts = dict.fromkeys(PredictionState, 0)
    latencies = []
    for state, latency in rows:
        counts[state] += 1
        latencies.append(latency)
    quantiles = None
    if latencies:
        quantiles = LatencyQuantiles(
            p50=percentile(latencies, 0.50),
            p90=percentile(latencies, 0.90),
            p95=percentile(latencies, 0.95),
        )
    return StatsResponse(
        total=len(rows),
        detected=counts[PredictionState.DETECTED],
        not_detected=counts[PredictionState.NOT_DETECTED],
        insufficient=counts[PredictionState.INSUFFICIENT],
        latency_ms=quantiles,
    )

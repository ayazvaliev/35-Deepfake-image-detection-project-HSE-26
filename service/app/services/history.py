from datetime import datetime, timezone

from sqlalchemy import String, case, cast, delete, func, select
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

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
        created_at=(row.created_at if row.created_at.tzinfo else row.created_at.replace(tzinfo=timezone.utc)),
        filename=row.filename,
        note=row.note,
        state=row.state,
        probability=row.probability,
        threshold=row.threshold,
        model_version=row.model_version,
        face=face,
        latency_ms=row.latency_ms,
    )


def _time_condition(db: Session, value: datetime, *, before: bool) -> ColumnElement[bool]:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Time filters require a timezone")
    boundary = value.astimezone(timezone.utc)
    if db.get_bind().dialect.name == "sqlite":
        rendered = cast(Prediction.created_at, String)
        normalized = case(
            (func.instr(rendered, ".") == 0, rendered + ".000000"),
            else_=func.substr(rendered + "000000", 1, 26),
        )
        bound = boundary.replace(tzinfo=None).isoformat(" ", timespec="microseconds")
        return normalized < bound if before else normalized >= bound
    return Prediction.created_at < boundary if before else Prediction.created_at >= boundary


def _filters(
    db: Session,
    user_id: int,
    state: PredictionState | None,
    model_version: str | None,
    created_from: datetime | None,
    created_before: datetime | None,
) -> list[ColumnElement[bool]]:
    conditions = [Prediction.user_id == user_id]
    if state is not None:
        conditions.append(Prediction.state == state)
    if model_version is not None:
        conditions.append(Prediction.model_version == model_version)
    if created_from is not None:
        conditions.append(_time_condition(db, created_from, before=False))
    if created_before is not None:
        conditions.append(_time_condition(db, created_before, before=True))
    return conditions


def list_history(
    db: Session,
    user_id: int,
    limit: int,
    offset: int,
    state: PredictionState | None,
    model_version: str | None,
    created_from: datetime | None = None,
    created_before: datetime | None = None,
) -> HistoryResponse:
    query = select(Prediction).where(
        *_filters(db, user_id, state, model_version, created_from, created_before)
    )
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = db.scalars(
        query.order_by(Prediction.created_at.desc(), Prediction.id.desc()).limit(limit).offset(offset)
    )
    return HistoryResponse(
        items=[prediction_response(row) for row in rows], total=total, limit=limit, offset=offset
    )


def get_prediction(db: Session, user_id: int, prediction_id: int) -> Prediction | None:
    return db.scalar(select(Prediction).where(Prediction.user_id == user_id, Prediction.id == prediction_id))


def update_note(db: Session, user_id: int, prediction_id: int, note: str | None) -> Prediction | None:
    row = get_prediction(db, user_id, prediction_id)
    if row is None:
        return None
    row.note = note
    db.commit()
    db.refresh(row)
    return row


def delete_prediction(db: Session, user_id: int, prediction_id: int) -> bool:
    row = get_prediction(db, user_id, prediction_id)
    if row is None:
        return False
    db.delete(row)
    db.commit()
    return True


def delete_history(db: Session, user_id: int) -> int:
    result = db.connection().execute(delete(Prediction).where(Prediction.user_id == user_id))
    db.commit()
    return result.rowcount


def percentile(values: list[float], quantile: float) -> float:
    index = quantile * (len(values) - 1)
    left = int(index)
    right = min(left + 1, len(values) - 1)
    return values[left] + (values[right] - values[left]) * (index - left)


def prediction_stats(
    db: Session,
    user_id: int,
    state: PredictionState | None = None,
    model_version: str | None = None,
    created_from: datetime | None = None,
    created_before: datetime | None = None,
) -> StatsResponse:
    rows = db.execute(
        select(Prediction.state, Prediction.latency_ms)
        .where(*_filters(db, user_id, state, model_version, created_from, created_before))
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

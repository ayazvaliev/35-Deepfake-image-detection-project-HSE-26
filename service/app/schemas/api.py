from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from app.db.models import PredictionState

Probability = Annotated[float, Field(ge=0, le=1)]


class ErrorResponse(BaseModel):
    detail: str


class InfoResponse(BaseModel):
    name: str
    description: str
    model_architecture: str
    model_version: str
    input: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    database_ready: bool
    model_ready: bool


class ModelResponse(BaseModel):
    version: str
    architecture: str
    threshold: Probability
    ready: bool


class FaceBox(BaseModel):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(gt=0)
    h: int = Field(gt=0)


class PredictionResponse(BaseModel):
    note: str | None = None
    id: int
    created_at: datetime
    filename: str
    state: PredictionState
    probability: Probability | None
    threshold: Probability
    model_version: str
    face: FaceBox | None
    latency_ms: float = Field(ge=0)


class HistoryResponse(BaseModel):
    items: list[PredictionResponse]
    total: int
    limit: int
    offset: int


class DeletedResponse(BaseModel):
    deleted: int


class LatencyQuantiles(BaseModel):
    p50: float
    p90: float
    p95: float


class StatsResponse(BaseModel):
    total: int
    detected: int
    not_detected: int
    insufficient: int
    latency_ms: LatencyQuantiles | None

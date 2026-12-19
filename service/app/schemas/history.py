from pydantic import BaseModel, ConfigDict, Field


class PredictionNoteUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    note: str | None = Field(max_length=1000)

from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import Request
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,
    )

    database_url: str = Field(default="sqlite:///./service.db", min_length=1, repr=False)
    database_echo: bool = False
    jwt_secret: SecretStr | None = Field(default=None, min_length=32, repr=False)
    jwt_algorithm: Literal["HS256"] = "HS256"
    jwt_ttl_minutes: int = Field(default=60, gt=0)
    model_version: str = Field(default="ft_flip_1.0_42", min_length=1, max_length=100)
    model_weights_path: Path | None = None
    model_metadata_path: Path | None = None
    yunet_model_path: Path | None = None
    model_cpu_threads: int = Field(default=1, ge=1, le=8)
    model_threshold: float = Field(default=0.962291, ge=0, le=1)
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, gt=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()


def get_app_settings(request: Request) -> Settings:
    settings = getattr(request.app.state, "settings", None)
    if settings is None:
        raise RuntimeError("Application settings are not initialized")
    return settings

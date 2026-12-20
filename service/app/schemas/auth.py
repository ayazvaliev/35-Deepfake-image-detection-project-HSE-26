from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, StringConstraints, field_validator

Username = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=3,
        max_length=64,
        pattern=r"^[a-zA-Z0-9_.-]+$",
    ),
]


class UserCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: Username
    password: SecretStr = Field(min_length=8, max_length=128)


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    created_at: datetime


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class AccessTokenClaims(BaseModel):
    model_config = ConfigDict(strict=True)

    sub: str
    iat: int
    exp: int
    account: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")

    @field_validator("sub")
    @classmethod
    def validate_subject(cls, value: str) -> str:
        if not value.isascii() or not value.isdecimal():
            raise ValueError("Invalid token subject")
        user_id = int(value)
        if user_id < 1 or user_id > 2**31 - 1 or str(user_id) != value:
            raise ValueError("Invalid token subject")
        return value

    @property
    def user_id(self) -> int:
        return int(self.sub)

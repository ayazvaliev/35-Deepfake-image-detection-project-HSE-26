from datetime import UTC, datetime, timedelta

import jwt
from fastapi import HTTPException, status
from jwt.exceptions import InvalidTokenError
from pwdlib import PasswordHash
from pwdlib.exceptions import UnknownHashError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import User
from app.schemas.auth import UserCreate

password_hash = PasswordHash.recommended()
dummy_password_hash = password_hash.hash("authentication-timing-placeholder")


def credentials_error() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_jwt_secret(settings: Settings) -> str:
    if settings.jwt_secret is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is unavailable: JWT_SECRET is not configured",
        )
    return settings.jwt_secret.get_secret_value()


def register_user(db: Session, payload: UserCreate) -> User:
    existing_user = db.scalar(select(User.id).where(User.username == payload.username))
    if existing_user is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already registered",
        )
    user = User(
        username=payload.username,
        hashed_password=password_hash.hash(payload.password.get_secret_value()),
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        if db.scalar(select(User.id).where(User.username == payload.username)) is not None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Username already registered",
            ) from None
        raise
    db.refresh(user)
    return user


def authenticate_user(db: Session, username: str, password: str) -> User | None:
    user = db.scalar(select(User).where(User.username == username.strip()))
    stored_hash = dummy_password_hash if user is None else user.hashed_password
    try:
        verified = password_hash.verify(password, stored_hash)
    except UnknownHashError:
        verified = False
    if not verified or user is None:
        return None
    return user


def create_access_token(user_id: int, settings: Settings) -> str:
    secret = get_jwt_secret(settings)
    issued_at = datetime.now(UTC)
    return jwt.encode(
        {
            "sub": str(user_id),
            "iat": issued_at,
            "exp": issued_at + timedelta(minutes=settings.jwt_ttl_minutes),
        },
        secret,
        algorithm="HS256",
    )


def decode_access_token(token: str, settings: Settings) -> int:
    secret = get_jwt_secret(settings)
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=["HS256"],
            options={"require": ["sub", "exp", "iat"]},
        )
        subject = payload["sub"]
        if not isinstance(subject, str) or not subject.isascii() or not subject.isdecimal():
            raise credentials_error()
        user_id = int(subject)
        if user_id <= 0 or str(user_id) != subject:
            raise credentials_error()
    except (InvalidTokenError, ValueError, OverflowError):
        raise credentials_error() from None
    return user_id

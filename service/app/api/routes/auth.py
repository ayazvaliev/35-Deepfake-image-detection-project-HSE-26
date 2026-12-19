from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm

from app.api.dependencies import CurrentUser, DbSession, SettingsDep
from app.schemas.api import ErrorResponse
from app.schemas.auth import Token, UserCreate, UserRead
from app.services.auth import authenticate_user, create_access_token, get_jwt_secret, register_user

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post(
    "/register",
    response_model=UserRead,
    status_code=status.HTTP_201_CREATED,
    responses={400: {"model": ErrorResponse, "description": "Username already registered"}},
)
def register(payload: UserCreate, db: DbSession) -> UserRead:
    return UserRead.model_validate(register_user(db, payload))


@router.post(
    "/token",
    response_model=Token,
    responses={
        401: {"model": ErrorResponse, "description": "Incorrect username or password"},
        503: {"model": ErrorResponse, "description": "JWT_SECRET is not configured"},
    },
)
def issue_token(
    form: Annotated[OAuth2PasswordRequestForm, Depends()],
    db: DbSession,
    settings: SettingsDep,
) -> Token:
    get_jwt_secret(settings)
    user = authenticate_user(db, form.username, form.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return Token(access_token=create_access_token(user, settings))


@router.get(
    "/me",
    response_model=UserRead,
    description="Return the current account. Older tokens without account binding require a new login.",
    responses={
        401: {"model": ErrorResponse, "description": "Invalid or expired token; sign in again"},
        503: {"model": ErrorResponse, "description": "JWT_SECRET is not configured"},
    },
)
def read_current_user(user: CurrentUser) -> UserRead:
    return UserRead.model_validate(user)

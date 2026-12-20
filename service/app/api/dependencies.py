import hmac
from typing import Annotated

from fastapi import Depends
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.core.config import Settings, get_app_settings
from app.db.models import User
from app.db.session import get_db
from app.services.auth import account_fingerprint, credentials_error, decode_access_token

DbSession = Annotated[Session, Depends(get_db)]
SettingsDep = Annotated[Settings, Depends(get_app_settings)]

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/token")


def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    db: DbSession,
    settings: SettingsDep,
) -> User:
    claims = decode_access_token(token, settings)
    user = db.get(User, claims.user_id)
    if user is None or not hmac.compare_digest(claims.account, account_fingerprint(user, settings)):
        raise credentials_error()
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]

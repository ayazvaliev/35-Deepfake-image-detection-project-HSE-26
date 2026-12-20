from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.api.routes.auth import router
from app.core.config import Settings
from app.db.base import Base
from app.db.models import User
from app.db.session import Database
from app.services.auth import password_hash

PASSWORD = "auth-test-password"
SECRET = "auth-tests-only-secret-" + "0" * 48
OTHER_SECRET = "other-auth-tests-only-secret-" + "1" * 48


@dataclass
class AuthContext:
    client: TestClient
    settings: Settings
    database: Database
    app: FastAPI


@pytest.fixture
def auth(tmp_path: Path) -> Iterator[AuthContext]:
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'auth.db'}",
        jwt_secret=SecretStr(SECRET),
    )
    database = Database(settings.database_url)
    Base.metadata.create_all(database.engine)
    app = FastAPI()
    app.state.settings = settings
    app.state.database = database
    app.include_router(router)
    try:
        with TestClient(app) as client:
            yield AuthContext(client, settings, database, app)
    finally:
        database.dispose()


def register(auth: AuthContext, username: str = "alice", password: str = PASSWORD) -> dict[str, Any]:
    response = auth.client.post("/auth/register", json={"username": username, "password": password})
    assert response.status_code == 201, response.text
    return response.json()


def login(auth: AuthContext, username: str = "alice", password: str = PASSWORD) -> str:
    response = auth.client.post("/auth/token", data={"username": username, "password": password})
    assert response.status_code == 200, response.text
    assert set(response.json()) == {"access_token", "token_type"}
    assert response.json()["token_type"] == "bearer"
    return response.json()["access_token"]


def headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def token_claims(token: str) -> dict[str, Any]:
    return jwt.decode(token, SECRET, algorithms=["HS256"])


def assert_unauthorized(response: Any) -> None:
    assert response.status_code == 401, response.text
    assert response.headers["www-authenticate"] == "Bearer"
    assert set(response.json()) == {"detail"}


def test_register_hashes_password_and_does_not_expose_it(auth: AuthContext) -> None:
    public = register(auth)
    assert set(public) == {"id", "username", "created_at"}
    assert public["username"] == "alice"
    with auth.database.session_factory() as session:
        user = session.get(User, public["id"])
        assert user is not None
        assert user.hashed_password.startswith("$argon2id$")
        assert user.hashed_password != PASSWORD
        assert password_hash.verify(PASSWORD, user.hashed_password)


def test_duplicate_registration_returns_400(auth: AuthContext) -> None:
    register(auth)
    duplicate = auth.client.post("/auth/register", json={"username": "alice", "password": PASSWORD})
    assert duplicate.status_code == 400
    assert duplicate.json() == {"detail": "Username already registered"}
    assert register(auth, "bob")["username"] == "bob"


@pytest.mark.parametrize(
    "payload",
    [
        {"username": "a", "password": PASSWORD},
        {"username": "with spaces", "password": PASSWORD},
        {"username": "alice", "password": "short"},
        {"username": "alice", "password": PASSWORD, "extra": True},
    ],
)
def test_invalid_registration_returns_422(auth: AuthContext, payload: dict[str, Any]) -> None:
    assert auth.client.post("/auth/register", json=payload).status_code == 422


def test_valid_jwt_resolves_current_account(auth: AuthContext) -> None:
    public = register(auth)
    token = login(auth)
    claims = token_claims(token)
    assert claims["sub"] == str(public["id"])
    assert isinstance(claims["iat"], int)
    assert claims["exp"] - claims["iat"] == auth.settings.jwt_ttl_minutes * 60
    assert len(claims["account"]) == 64
    int(claims["account"], 16)
    response = auth.client.get("/auth/me", headers=headers(token))
    assert response.status_code == 200
    assert response.json() == public
    assert "hashed_password" not in response.text
    assert token_claims(login(auth))["account"] == claims["account"]


def test_wrong_and_unknown_credentials_return_same_401(auth: AuthContext) -> None:
    register(auth)
    wrong = auth.client.post("/auth/token", data={"username": "alice", "password": "incorrect"})
    unknown = auth.client.post("/auth/token", data={"username": "unknown", "password": "incorrect"})
    assert_unauthorized(wrong)
    assert_unauthorized(unknown)
    assert wrong.json() == unknown.json()


@pytest.mark.parametrize("authorization", [None, "Basic abc", "Bearer", "Bearer invalid"])
def test_missing_or_malformed_bearer_returns_401(auth: AuthContext, authorization: str | None) -> None:
    request_headers = {} if authorization is None else {"Authorization": authorization}
    assert_unauthorized(auth.client.get("/auth/me", headers=request_headers))


@pytest.mark.parametrize(
    "case",
    [
        "expired",
        "future_iat",
        "wrong_signature",
        "wrong_algorithm",
        "legacy_missing_account",
        "missing_exp",
        "missing_iat",
        "invalid_account",
        "non_ascii_account",
        "wrong_account",
        "non_string_subject",
        "zero_subject",
        "negative_subject",
        "leading_zero_subject",
        "non_decimal_subject",
        "database_integer_overflow_subject",
        "integer_overflow_subject",
    ],
)
def test_invalid_jwt_is_rejected(auth: AuthContext, case: str) -> None:
    register(auth)
    claims = token_claims(login(auth))
    key = SECRET
    algorithm = "HS256"
    now = datetime.now(UTC)
    if case == "expired":
        claims.update(iat=now - timedelta(minutes=2), exp=now - timedelta(minutes=1))
    elif case == "future_iat":
        claims.update(iat=now + timedelta(minutes=1), exp=now + timedelta(minutes=2))
    elif case == "wrong_signature":
        key = OTHER_SECRET
    elif case == "wrong_algorithm":
        algorithm = "HS384"
    elif case == "legacy_missing_account":
        del claims["account"]
    elif case == "missing_exp":
        del claims["exp"]
    elif case == "missing_iat":
        del claims["iat"]
    elif case == "invalid_account":
        claims["account"] = "not-a-fingerprint"
    elif case == "non_ascii_account":
        claims["account"] = "é" * 64
    elif case == "wrong_account":
        claims["account"] = "0" * 64
    elif case == "non_string_subject":
        claims["sub"] = 1
    elif case == "zero_subject":
        claims["sub"] = "0"
    elif case == "negative_subject":
        claims["sub"] = "-1"
    elif case == "leading_zero_subject":
        claims["sub"] = "01"
    elif case == "non_decimal_subject":
        claims["sub"] = "one"
    elif case == "database_integer_overflow_subject":
        claims["sub"] = str(2**31)
    elif case == "integer_overflow_subject":
        claims["sub"] = str(2**63)
    token = jwt.encode(claims, key, algorithm=algorithm)
    assert_unauthorized(auth.client.get("/auth/me", headers=headers(token)))


def test_deleted_account_token_is_rejected(auth: AuthContext) -> None:
    public = register(auth)
    token = login(auth)
    with auth.database.session_factory() as session:
        user = session.get(User, public["id"])
        assert user is not None
        session.delete(user)
        session.commit()
    assert_unauthorized(auth.client.get("/auth/me", headers=headers(token)))


def test_recreated_account_with_reused_sqlite_id_rejects_old_token(auth: AuthContext) -> None:
    original = register(auth)
    old_token = login(auth)
    with auth.database.session_factory() as session:
        user = session.get(User, original["id"])
        assert user is not None
        old_hash = user.hashed_password
        session.delete(user)
        session.commit()
    replacement = register(auth)
    assert replacement["id"] == original["id"]
    with auth.database.session_factory() as session:
        user = session.get(User, replacement["id"])
        assert user is not None and user.hashed_password != old_hash
    new_token = login(auth)
    assert token_claims(old_token)["sub"] == token_claims(new_token)["sub"]
    assert token_claims(old_token)["account"] != token_claims(new_token)["account"]
    assert_unauthorized(auth.client.get("/auth/me", headers=headers(old_token)))
    assert auth.client.get("/auth/me", headers=headers(new_token)).json() == replacement


def test_replaced_password_hash_invalidates_existing_token(auth: AuthContext) -> None:
    public = register(auth)
    token = login(auth)
    replacement_password = "replacement-auth-password"
    with auth.database.session_factory() as session:
        user = session.get(User, public["id"])
        assert user is not None
        user.hashed_password = password_hash.hash(replacement_password)
        session.commit()
    assert_unauthorized(auth.client.get("/auth/me", headers=headers(token)))
    new_token = login(auth, password=replacement_password)
    assert auth.client.get("/auth/me", headers=headers(new_token)).status_code == 200


def test_missing_secret_keeps_registration_available_and_auth_explicit(auth: AuthContext) -> None:
    register(auth)
    token = login(auth)
    auth.app.state.settings = auth.settings.model_copy(update={"jwt_secret": None})
    assert register(auth, "without_secret")["username"] == "without_secret"
    issuance = auth.client.post("/auth/token", data={"username": "alice", "password": PASSWORD})
    verification = auth.client.get("/auth/me", headers=headers(token))
    assert issuance.status_code == verification.status_code == 503
    assert issuance.json() == verification.json()
    assert "JWT_SECRET" in issuance.json()["detail"]


def test_auth_openapi_exposes_oauth_and_error_schemas(auth: AuthContext) -> None:
    schema = auth.client.get("/openapi.json").json()
    oauth = schema["components"]["securitySchemes"]["OAuth2PasswordBearer"]
    assert oauth["flows"]["password"]["tokenUrl"] == "auth/token"
    for path, method, codes in [
        ("/auth/register", "post", ["400"]),
        ("/auth/token", "post", ["401", "503"]),
        ("/auth/me", "get", ["401", "503"]),
    ]:
        responses = schema["paths"][path][method]["responses"]
        for code in codes:
            assert responses[code]["content"]["application/json"]["schema"]["$ref"].endswith("/ErrorResponse")
    current = schema["paths"]["/auth/me"]["get"]
    assert current["security"] == [{"OAuth2PasswordBearer": []}]
    assert current["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith("/UserRead")

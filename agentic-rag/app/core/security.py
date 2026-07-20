"""JWT-based auth for local demo user accounts.

This case study seeds a fixed set of demo users (see app/core/users.py) and
issues/verifies its own JWTs. For a real deployment, the more realistic setup
is usually to delegate authentication to an existing IdP (Okta, Azure AD, etc.)
via OIDC: the IdP issues the token, and this module's role would shrink to
just `verify_token` — swapped to validate the IdP's signature against its
published JWKS instead of a shared HS256 secret — plus mapping IdP group/role
claims onto the ROLE_ALLOWED_CATEGORIES table in app/core/users.py. Login and
refresh would no longer be local endpoints at all; the client would talk to
the IdP directly and only ever hand this API an already-issued access token.
"""

import uuid
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from pydantic import BaseModel

from app.core.config import settings


class TokenPayload(BaseModel):
    sub: str  # user_id
    roles: list[str]
    token_type: str  # "access" or "refresh"
    iat: int
    exp: int
    jti: str


class InvalidTokenError(Exception):
    pass


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))


def _create_token(user_id: str, roles: list[str], token_type: str, expires_delta: timedelta) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "roles": roles,
        "token_type": token_type,
        "iat": int(now.timestamp()),
        "exp": int((now + expires_delta).timestamp()),
        "jti": str(uuid.uuid4()),
    }
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def create_access_token(user_id: str, roles: list[str]) -> str:
    return _create_token(
        user_id, roles, "access", timedelta(minutes=settings.jwt_access_token_expire_minutes)
    )


def create_refresh_token(user_id: str, roles: list[str]) -> str:
    return _create_token(
        user_id, roles, "refresh", timedelta(days=settings.jwt_refresh_token_expire_days)
    )


def verify_token(token: str, expected_type: str | None = None) -> TokenPayload:
    try:
        raw = jwt.decode(token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])
    except jwt.ExpiredSignatureError as exc:
        raise InvalidTokenError("Token has expired.") from exc
    except jwt.InvalidTokenError as exc:
        raise InvalidTokenError("Invalid token.") from exc

    payload = TokenPayload.model_validate(raw)
    if expected_type is not None and payload.token_type != expected_type:
        raise InvalidTokenError(f"Expected a {expected_type} token, got {payload.token_type}.")
    return payload

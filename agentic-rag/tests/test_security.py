from datetime import timedelta

import jwt
import pytest
from fastapi import HTTPException

from app.api.dependencies import CurrentUser, get_current_user, require_role
from app.core.config import settings
from app.core.security import (
    InvalidTokenError,
    create_access_token,
    create_refresh_token,
    hash_password,
    verify_password,
    verify_token,
)
from app.core.users import get_allowed_categories


# ---- password hashing ----


def test_hash_password_round_trip() -> None:
    hashed = hash_password("s3cret")
    assert verify_password("s3cret", hashed) is True


def test_verify_password_rejects_wrong_password() -> None:
    hashed = hash_password("s3cret")
    assert verify_password("wrong", hashed) is False


def test_hash_password_does_not_store_plaintext() -> None:
    hashed = hash_password("s3cret")
    assert "s3cret" not in hashed


# ---- token create/verify ----


def test_access_token_round_trip() -> None:
    token = create_access_token("alice", ["employee"])
    payload = verify_token(token, expected_type="access")

    assert payload.sub == "alice"
    assert payload.roles == ["employee"]
    assert payload.token_type == "access"


def test_refresh_token_round_trip() -> None:
    token = create_refresh_token("alice", ["employee"])
    payload = verify_token(token, expected_type="refresh")

    assert payload.token_type == "refresh"


def test_verify_token_rejects_wrong_expected_type() -> None:
    token = create_access_token("alice", ["employee"])
    with pytest.raises(InvalidTokenError):
        verify_token(token, expected_type="refresh")


def test_verify_token_rejects_garbage() -> None:
    with pytest.raises(InvalidTokenError):
        verify_token("not-a-real-token")


def test_verify_token_rejects_expired_token() -> None:
    now_payload = {
        "sub": "alice",
        "roles": ["employee"],
        "token_type": "access",
        "iat": 0,
        "exp": 1,  # long expired
        "jti": "test",
    }
    expired = jwt.encode(now_payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)

    with pytest.raises(InvalidTokenError):
        verify_token(expired)


def test_verify_token_rejects_wrong_secret() -> None:
    token = jwt.encode(
        {"sub": "alice", "roles": ["employee"], "token_type": "access", "iat": 0, "exp": 9999999999, "jti": "x"},
        "a-different-secret",
        algorithm=settings.jwt_algorithm,
    )
    with pytest.raises(InvalidTokenError):
        verify_token(token)


# ---- role -> category mapping ----


def test_get_allowed_categories_employee() -> None:
    assert get_allowed_categories(["employee"]) == ["HR", "Travel"]


def test_get_allowed_categories_hr_admin_gets_everything() -> None:
    categories = get_allowed_categories(["hr_admin"])
    assert set(categories) == {"HR", "Compliance", "Travel", "Healthcare"}


def test_get_allowed_categories_compliance_officer_gets_everything() -> None:
    categories = get_allowed_categories(["compliance_officer"])
    assert set(categories) == {"HR", "Compliance", "Travel", "Healthcare"}


def test_get_allowed_categories_unknown_role_denies_by_default() -> None:
    assert get_allowed_categories(["not_a_real_role"]) == []


def test_get_allowed_categories_unions_multiple_roles() -> None:
    categories = get_allowed_categories(["employee", "not_a_real_role"])
    assert categories == ["HR", "Travel"]


# ---- FastAPI dependencies ----


def test_get_current_user_returns_user_for_valid_token() -> None:
    token = create_access_token("alice", ["employee"])

    current_user = get_current_user(token)

    assert current_user.user_id == "alice"
    assert current_user.roles == ["employee"]
    assert current_user.allowed_categories == ["HR", "Travel"]


def test_get_current_user_rejects_invalid_token() -> None:
    with pytest.raises(HTTPException) as exc_info:
        get_current_user("garbage")
    assert exc_info.value.status_code == 401


def test_get_current_user_rejects_refresh_token() -> None:
    refresh_token = create_refresh_token("alice", ["employee"])
    with pytest.raises(HTTPException) as exc_info:
        get_current_user(refresh_token)
    assert exc_info.value.status_code == 401


def test_require_role_allows_matching_role() -> None:
    check = require_role("hr_admin")
    user = CurrentUser(user_id="hbob", roles=["hr_admin"], allowed_categories=[])

    assert check(user) is user


def test_require_role_rejects_non_matching_role() -> None:
    check = require_role("hr_admin")
    user = CurrentUser(user_id="alice", roles=["employee"], allowed_categories=[])

    with pytest.raises(HTTPException) as exc_info:
        check(user)
    assert exc_info.value.status_code == 403


def test_require_role_accepts_any_of_multiple_roles() -> None:
    check = require_role("hr_admin", "compliance_officer")
    user = CurrentUser(user_id="carla", roles=["compliance_officer"], allowed_categories=[])

    assert check(user) is user

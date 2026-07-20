from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel

from app.core.security import (
    InvalidTokenError,
    create_access_token,
    create_refresh_token,
    verify_password,
    verify_token,
)
from app.core.users import DEMO_USERS

router = APIRouter(prefix="/auth", tags=["auth"])


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class RefreshRequest(BaseModel):
    refresh_token: str


@router.post("/login", response_model=TokenResponse)
def login(form_data: OAuth2PasswordRequestForm = Depends()) -> TokenResponse:
    user = DEMO_USERS.get(form_data.username)
    if user is None or not verify_password(form_data.password, user.password_hash):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid username or password.")

    return TokenResponse(
        access_token=create_access_token(user.user_id, user.roles),
        refresh_token=create_refresh_token(user.user_id, user.roles),
    )


@router.post("/refresh", response_model=TokenResponse)
def refresh(request: RefreshRequest) -> TokenResponse:
    try:
        payload = verify_token(request.refresh_token, expected_type="refresh")
    except InvalidTokenError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, str(exc)) from exc

    return TokenResponse(
        access_token=create_access_token(payload.sub, payload.roles),
        refresh_token=create_refresh_token(payload.sub, payload.roles),
    )

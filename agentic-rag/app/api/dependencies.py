from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel

from app.core.security import InvalidTokenError, verify_token
from app.core.users import get_allowed_categories

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")


class CurrentUser(BaseModel):
    user_id: str
    roles: list[str]
    allowed_categories: list[str]


def get_current_user(token: str = Depends(oauth2_scheme)) -> CurrentUser:
    try:
        payload = verify_token(token, expected_type="access")
    except InvalidTokenError as exc:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, str(exc), headers={"WWW-Authenticate": "Bearer"}
        ) from exc

    return CurrentUser(
        user_id=payload.sub,
        roles=payload.roles,
        allowed_categories=get_allowed_categories(payload.roles),
    )


def require_role(*roles: str):
    """Endpoint-level restriction: caller must have at least one of `roles`."""

    def _check(current_user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
        if not set(current_user.roles) & set(roles):
            raise HTTPException(
                status.HTTP_403_FORBIDDEN, f"Requires one of roles: {', '.join(roles)}."
            )
        return current_user

    return _check

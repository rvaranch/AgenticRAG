"""Demo user directory and role -> doc_category access mapping for the case study.

In a real deployment this would be an actual user/identity store (or gone
entirely, in favor of an IdP — see app/core/security.py's module docstring);
here it's a small fixed seed so the RBAC wiring has something concrete to
demonstrate against.
"""

from pydantic import BaseModel

from app.core.security import hash_password

ALL_DOC_CATEGORIES = ["HR", "Compliance", "Travel", "Healthcare"]

# Deny-by-default: a role not listed here (or an unrecognized one) gets no
# categories, not "all of them" — unlisted-category safety should fail closed.
ROLE_ALLOWED_CATEGORIES: dict[str, list[str]] = {
    "employee": ["HR", "Travel"],
    "hr_admin": list(ALL_DOC_CATEGORIES),
    "compliance_officer": list(ALL_DOC_CATEGORIES),
}

ROLES_ALLOWED_TO_MANAGE_DOCUMENTS = {"hr_admin"}


class DemoUser(BaseModel):
    user_id: str
    username: str
    password_hash: str
    roles: list[str]


def _seed_users() -> dict[str, DemoUser]:
    # (username, password, roles) — passwords are plaintext only here, at seed
    # time, so they can be hashed; nothing plaintext is ever stored or logged.
    seed = [
        ("alice", "employee-pass", ["employee"]),
        ("hbob", "hradmin-pass", ["hr_admin"]),
        ("carla", "compliance-pass", ["compliance_officer"]),
    ]
    return {
        username: DemoUser(
            user_id=username, username=username, password_hash=hash_password(password), roles=roles
        )
        for username, password, roles in seed
    }


DEMO_USERS: dict[str, DemoUser] = _seed_users()


def get_allowed_categories(roles: list[str]) -> list[str]:
    """Union of allowed categories across all of a user's roles."""
    allowed: set[str] = set()
    for role in roles:
        allowed.update(ROLE_ALLOWED_CATEGORIES.get(role, []))
    return sorted(allowed)

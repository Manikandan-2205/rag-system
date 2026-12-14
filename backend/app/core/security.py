"""Password hashing, JWT session tokens, and FastAPI authorization dependencies."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID

import jwt
from fastapi import Depends, HTTPException, Request, status

from app.models.schemas import UserPublic

SESSION_COOKIE_NAME = "rag_session"
PBKDF2_ITERATIONS = 200_000


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    """Authorized caller context attached to protected requests."""

    user_id: UUID | None
    email: str
    full_name: str
    role: str
    tenant_id: str

    def to_public(self) -> UserPublic:
        return UserPublic(
            id=self.user_id,
            email=self.email,
            full_name=self.full_name,
            role=self.role,
            tenant_id=self.tenant_id,
        )


def hash_password(password: str) -> str:
    """Hash password with PBKDF2-HMAC-SHA256 and a random salt."""
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify plaintext password against stored PBKDF2-HMAC-SHA256 hash."""
    try:
        scheme, iter_str, salt, expected_digest = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
    except ValueError:
        return False

    actual_digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iterations,
    ).hex()
    return hmac.compare_digest(actual_digest, expected_digest)


def hash_token(token: str) -> str:
    """Hash session token with SHA-256 before storing or querying in Neon."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_session_token(
    user_id: UUID,
    email: str,
    role: str,
    tenant_id: str,
    secret_key: str,
    ttl_hours: int,
) -> tuple[str, datetime]:
    """Create a signed HS256 JWT session token and its expiration timestamp."""
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(hours=ttl_hours)
    payload = {
        "sub": str(user_id),
        "email": email,
        "role": role,
        "tenant_id": tenant_id,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
        "jti": secrets.token_hex(12),
    }
    token = jwt.encode(payload, secret_key, algorithm="HS256")
    return token, expires_at


def extract_token(request: Request) -> str | None:
    """Read Bearer token from Authorization header or HttpOnly session cookie."""
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return request.cookies.get(SESSION_COOKIE_NAME)


async def get_current_user(request: Request) -> AuthenticatedPrincipal:
    """Resolve and validate the current user session; respects AUTH_REQUIRED."""
    settings = request.app.state.settings
    token = extract_token(request)

    if not token:
        if settings.AUTH_REQUIRED:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required.",
            )
        return AuthenticatedPrincipal(
            user_id=None,
            email="anonymous@local",
            full_name="Local Developer",
            role="admin",
            tenant_id="default",
        )

    try:
        jwt.decode(token, settings.AUTH_SECRET_KEY, algorithms=["HS256"])
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired session token.",
        ) from exc

    session_row = await request.app.state.neon.get_valid_auth_session(hash_token(token))
    if session_row is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session has been revoked or expired.",
        )

    _, user = session_row
    return AuthenticatedPrincipal(
        user_id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role,
        tenant_id=user.tenant_id,
    )


def require_role(*allowed_roles: str):
    """Dependency factory enforcing role-based authorization."""

    async def _guard(
        principal: AuthenticatedPrincipal = Depends(get_current_user),
    ) -> AuthenticatedPrincipal:
        if principal.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions for this operation.",
            )
        return principal

    return _guard

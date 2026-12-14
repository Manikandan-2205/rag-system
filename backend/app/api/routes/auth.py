"""Authentication and session management endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from app.core.security import (
    SESSION_COOKIE_NAME,
    AuthenticatedPrincipal,
    create_session_token,
    extract_token,
    get_current_user,
    hash_password,
    hash_token,
    verify_password,
)
from app.models.schemas import AuthResponse, LoginRequest, RegisterRequest, UserPublic

router = APIRouter(prefix="/api/auth", tags=["auth"])


def _set_session_cookie(response: Response, token: str, ttl_hours: int) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=ttl_hours * 3600,
    )


@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
async def register(
    payload: RegisterRequest,
    request: Request,
    response: Response,
) -> AuthResponse:
    """Register a new user and create a server-backed session."""
    neon = request.app.state.neon
    settings = request.app.state.settings

    existing = await neon.get_user_by_email(payload.email)
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user = await neon.create_user(
        email=payload.email,
        full_name=payload.full_name,
        password_hash=hash_password(payload.password),
        role="user",
        tenant_id=payload.tenant_id,
    )
    token, expires_at = create_session_token(
        user_id=user.id,
        email=user.email,
        role=user.role,
        tenant_id=user.tenant_id,
        secret_key=settings.AUTH_SECRET_KEY,
        ttl_hours=settings.AUTH_SESSION_TTL_HOURS,
    )
    await neon.create_auth_session(
        user_id=user.id,
        token_hash=hash_token(token),
        expires_at=expires_at,
        user_agent=request.headers.get("User-Agent"),
    )
    _set_session_cookie(response, token, settings.AUTH_SESSION_TTL_HOURS)
    return AuthResponse(
        access_token=token,
        user=UserPublic(
            id=user.id,
            email=user.email,
            full_name=user.full_name,
            role=user.role,
            tenant_id=user.tenant_id,
        ),
    )


@router.post("/login", response_model=AuthResponse)
async def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
) -> AuthResponse:
    """Authenticate user credentials and issue a revocable session."""
    neon = request.app.state.neon
    settings = request.app.state.settings

    user = await neon.get_user_by_email(payload.email)
    if user is None or not user.is_active or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    token, expires_at = create_session_token(
        user_id=user.id,
        email=user.email,
        role=user.role,
        tenant_id=user.tenant_id,
        secret_key=settings.AUTH_SECRET_KEY,
        ttl_hours=settings.AUTH_SESSION_TTL_HOURS,
    )
    await neon.create_auth_session(
        user_id=user.id,
        token_hash=hash_token(token),
        expires_at=expires_at,
        user_agent=request.headers.get("User-Agent"),
    )
    _set_session_cookie(response, token, settings.AUTH_SESSION_TTL_HOURS)
    return AuthResponse(
        access_token=token,
        user=UserPublic(
            id=user.id,
            email=user.email,
            full_name=user.full_name,
            role=user.role,
            tenant_id=user.tenant_id,
        ),
    )


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(request: Request, response: Response) -> None:
    """Revoke the active session token and clear session cookie."""
    token = extract_token(request)
    if token:
        await request.app.state.neon.revoke_auth_session(hash_token(token))
    response.delete_cookie(SESSION_COOKIE_NAME)


@router.get("/me", response_model=UserPublic)
async def me(
    principal: AuthenticatedPrincipal = Depends(get_current_user),
) -> UserPublic:
    """Return the currently authenticated user profile."""
    return principal.to_public()

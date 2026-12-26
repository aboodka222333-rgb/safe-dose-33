"""JWT authentication, Argon2 hashing, RBAC scopes, and dual-DB routing dependencies."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer, SecurityScopes

from app.config import (
    ACCESS_TOKEN_EXPIRE_MINUTES,
    DEMO_TOKEN_EXPIRE_MINUTES,
    JWT_ALGORITHM,
    JWT_SECRET,
)

# Prefer pwdlib[argon2]; fall back cleanly to argon2-cffi if unavailable.
try:
    from pwdlib import PasswordHash
    from pwdlib.hashers.argon2 import Argon2Hasher

    _password_hasher = PasswordHash((Argon2Hasher(),))

    def hash_password(plain: str) -> str:
        return _password_hasher.hash(plain)

    def verify_password(plain: str, hashed: str) -> bool:
        try:
            return bool(_password_hasher.verify(plain, hashed))
        except Exception:
            return False
except ImportError:
    from argon2 import PasswordHasher as _Argon2Raw
    from argon2.exceptions import VerifyMismatchError

    _raw_argon2 = _Argon2Raw()

    def hash_password(plain: str) -> str:
        return _raw_argon2.hash(plain)

    def verify_password(plain: str, hashed: str) -> bool:
        try:
            return bool(_raw_argon2.verify(hashed, plain))
        except (VerifyMismatchError, Exception):
            return False


ROLE_SCOPES: dict[str, list[str]] = {
    "patient": ["patient:read", "patient:write"],
    "pharmacist": ["clinical:read", "clinical:write", "patient:read"],
    "doctor": ["clinical:read", "clinical:write", "patient:read"],
    "developer": ["dev:sandbox", "clinical:read"],
}

ROLE_DEFAULT_ROUTE: dict[str, str] = {
    "patient": "/patient",
    "pharmacist": "/clinical",
    "doctor": "/clinical",
    "developer": "/developers",
}

VALID_ROLES = tuple(ROLE_SCOPES.keys())

bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthUser:
    sub: str
    email: str
    name: str
    role: str
    scopes: list[str]
    is_demo: bool

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.sub,
            "email": self.email,
            "full_name": self.name,
            "role": self.role,
            "scopes": self.scopes,
            "is_demo": self.is_demo,
            "redirect_to": ROLE_DEFAULT_ROUTE.get(self.role, "/"),
        }


def build_scopes_for_role(role: str, *, is_demo: bool = False) -> list[str]:
    base = list(ROLE_SCOPES.get(role, []))
    if is_demo and "demo:readonly" not in base:
        base.append("demo:readonly")
    return base


def create_access_token(
    *,
    sub: str,
    email: str,
    name: str,
    role: str,
    is_demo: bool = False,
) -> tuple[str, int]:
    minutes = DEMO_TOKEN_EXPIRE_MINUTES if is_demo else ACCESS_TOKEN_EXPIRE_MINUTES
    now = datetime.now(timezone.utc)
    exp = now + timedelta(minutes=minutes)
    payload = {
        "sub": sub,
        "email": email,
        "name": name,
        "role": role,
        "scopes": build_scopes_for_role(role, is_demo=is_demo),
        "is_demo": bool(is_demo),
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    token = jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)
    return token, minutes * 60


def decode_token(token: str) -> AuthUser:
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token expired.",
        ) from exc
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
        ) from exc

    sub = str(payload.get("sub") or "")
    role = str(payload.get("role") or "")
    if not sub or role not in ROLE_SCOPES:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed authentication token claims.",
        )
    scopes = [str(s) for s in (payload.get("scopes") or [])]
    return AuthUser(
        sub=sub,
        email=str(payload.get("email") or ""),
        name=str(payload.get("name") or ""),
        role=role,
        scopes=scopes,
        is_demo=bool(payload.get("is_demo", False)),
    )


def get_optional_user(request: Request) -> AuthUser | None:
    auth_header = request.headers.get("authorization") or request.headers.get("Authorization")
    if not auth_header or not auth_header.lower().startswith("bearer "):
        return None
    token = auth_header.split(" ", 1)[1].strip()
    if not token:
        return None
    try:
        return decode_token(token)
    except HTTPException:
        return None


def get_current_user(
    security_scopes: SecurityScopes,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> AuthUser:
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user = decode_token(credentials.credentials)
    for scope in security_scopes.scopes:
        if scope not in user.scopes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient permissions. Required scope: {scope}.",
            )
    return user


def get_request_db(request: Request) -> Path:
    """Strict dual-DB router: demo JWT -> demo_seed.sqlite, otherwise -> prod.sqlite."""
    user = get_optional_user(request)
    if user is not None and user.is_demo:
        demo_path = getattr(request.app.state, "demo_db_path", None)
        if demo_path is not None:
            return Path(demo_path)
    return Path(request.app.state.db_path)

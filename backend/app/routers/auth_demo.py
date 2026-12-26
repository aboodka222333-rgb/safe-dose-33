"""Authentication, RBAC registration/login, and synthetic Demo Sandbox endpoints."""
from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException, Request, Security, status
from pydantic import BaseModel, Field

from app.auth import (
    ROLE_DEFAULT_ROUTE,
    VALID_ROLES,
    AuthUser,
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from app.db.database import create_user, get_user_by_email
from app.db.demo_seed import load_demo_fixture, seed_demo_db

router = APIRouter(prefix="/api", tags=["Auth & Demo Sandbox"])


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=4, max_length=160)
    password: str = Field(..., min_length=8, max_length=128)
    full_name: str = Field(..., min_length=2, max_length=120)
    role: str = Field(default="patient", pattern="^(patient|pharmacist|doctor|developer)$")


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=4, max_length=160)
    password: str = Field(..., min_length=1, max_length=128)


class SwitchRoleRequest(BaseModel):
    role: str = Field(..., pattern="^(patient|pharmacist|doctor|developer)$")


@router.post("/auth/register", status_code=status.HTTP_201_CREATED)
async def register(payload: RegisterRequest, request: Request):
    prod_db = request.app.state.db_path
    existing = get_user_by_email(payload.email, db_path=prod_db)
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user_id = f"usr-{uuid.uuid4().hex[:12]}"
    user_row = create_user(
        user_id=user_id,
        email=payload.email,
        password_hash=hash_password(payload.password),
        full_name=payload.full_name,
        role=payload.role,
        is_demo=False,
        db_path=prod_db,
    )
    token, expires_in = create_access_token(
        sub=user_row["id"],
        email=user_row["email"],
        name=user_row["full_name"],
        role=user_row["role"],
        is_demo=False,
    )
    redirect_to = ROLE_DEFAULT_ROUTE[user_row["role"]]
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": expires_in,
        "redirect_to": redirect_to,
        "user": {
            **user_row,
            "redirect_to": redirect_to,
        },
    }


@router.post("/auth/login")
async def login(payload: LoginRequest, request: Request):
    prod_db = request.app.state.db_path
    user_row = get_user_by_email(payload.email, db_path=prod_db)
    if user_row is None or not verify_password(payload.password, user_row["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    token, expires_in = create_access_token(
        sub=user_row["id"],
        email=user_row["email"],
        name=user_row["full_name"],
        role=user_row["role"],
        is_demo=False,
    )
    redirect_to = ROLE_DEFAULT_ROUTE[user_row["role"]]
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": expires_in,
        "redirect_to": redirect_to,
        "user": {
            "id": user_row["id"],
            "email": user_row["email"],
            "full_name": user_row["full_name"],
            "role": user_row["role"],
            "is_demo": False,
            "redirect_to": redirect_to,
        },
    }


@router.get("/auth/me")
async def auth_me(user: AuthUser = Security(get_current_user)):
    return {"user": user.to_public_dict()}


@router.post("/demo/switch-role")
async def demo_switch_role(payload: SwitchRoleRequest, request: Request):
    if payload.role not in VALID_ROLES:
        raise HTTPException(status_code=400, detail="Unsupported demo role.")

    demo_db = request.app.state.demo_db_path
    seed_demo_db(demo_db, reset=False)

    fixture = load_demo_fixture()
    persona = next((p for p in fixture["personas"] if p["role"] == payload.role), None)
    if persona is None:
        raise HTTPException(status_code=500, detail="Demo persona fixture missing.")

    token, expires_in = create_access_token(
        sub=persona["id"],
        email=persona["email"],
        name=persona["full_name"],
        role=persona["role"],
        is_demo=True,
    )
    redirect_to = ROLE_DEFAULT_ROUTE[persona["role"]]
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": expires_in,
        "redirect_to": redirect_to,
        "db_isolated": "demo_seed.sqlite",
        "user": {
            "id": persona["id"],
            "email": persona["email"],
            "full_name": persona["full_name"],
            "full_name_ar": persona.get("full_name_ar", persona["full_name"]),
            "role": persona["role"],
            "is_demo": True,
            "redirect_to": redirect_to,
        },
    }


@router.post("/demo/reset")
async def demo_reset(request: Request):
    demo_db = request.app.state.demo_db_path
    info = seed_demo_db(demo_db, reset=True)
    return {
        "status": "reset",
        "db": info["db"],
        "users": info["users"],
        "seeded_medications": info["seeded_medications"],
    }

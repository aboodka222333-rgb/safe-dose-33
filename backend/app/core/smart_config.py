"""SMART on FHIR & Epic OAuth2 configuration loader (environment-driven, zero secrets)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Query

from app.config import BACKEND_DIR

EPIC_SANDBOX_FHIR_BASE_URL = "https://fhir.epic.com/interconnect-fhir-oauth/api/FHIR/R4"
EPIC_SANDBOX_AUTHORIZE_URL = "https://fhir.epic.com/interconnect-fhir-oauth/oauth2/authorize"
EPIC_SANDBOX_TOKEN_URL = "https://fhir.epic.com/interconnect-fhir-oauth/oauth2/token"


def _load_env_file_defaults() -> Dict[str, str]:
    """Read key=value defaults from backend/.env or backend/.env.example when unset in os.environ."""
    values: Dict[str, str] = {}
    for candidate in (BACKEND_DIR / ".env.example", BACKEND_DIR / ".env"):
        if not candidate.is_file():
            continue
        try:
            for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                values[key.strip()] = val.strip().strip('"').strip("'")
        except OSError:
            continue
    return values


def _get_env(key: str, default: str = "") -> str:
    val = os.getenv(key)
    if val is not None and val.strip() != "":
        return val.strip()
    file_defaults = _load_env_file_defaults()
    return file_defaults.get(key, default).strip()


def get_epic_env(override_env: Optional[str] = None) -> str:
    """Return normalized Epic environment ('sandbox' or 'production')."""
    raw = (override_env if override_env is not None else _get_env("EPIC_ENV", "sandbox")).strip().lower()
    if raw in ("production", "prod"):
        return "production"
    return "sandbox"


def get_active_client_id(epic_env: Optional[str] = None) -> str:
    """Resolve active Epic SMART on FHIR client_id for sandbox vs production."""
    resolved_env = get_epic_env(epic_env)
    if resolved_env == "production":
        return _get_env("EPIC_PROD_CLIENT_ID", "")
    return _get_env("EPIC_NON_PROD_CLIENT_ID", "")


def get_smart_redirect_uri() -> str:
    return _get_env("SMART_REDIRECT_URI", "https://safe-dose-330.netlify.app/smart/callback")


def get_smart_scopes() -> str:
    return _get_env(
        "SMART_SCOPES",
        "launch/patient openid fhirUser patient/Patient.read patient/Medication.read patient/MedicationRequest.read",
    )


def get_smart_oauth2_metadata(iss: Optional[str] = None) -> Dict[str, Any]:
    """Build public SMART on FHIR R4 OAuth2 launch metadata (zero private keys/secrets)."""
    epic_env = get_epic_env()
    client_id = get_active_client_id(epic_env)
    redirect_uri = get_smart_redirect_uri()
    scopes = get_smart_scopes()
    scopes_list: List[str] = [s for s in scopes.split() if s]
    fhir_base_url = (iss or "").strip() or EPIC_SANDBOX_FHIR_BASE_URL

    return {
        "epic_env": epic_env,
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "scopes": scopes,
        "scopes_list": scopes_list,
        "fhir_version": "R4",
        "fhir_base_url": fhir_base_url,
        "oauth2": {
            "authorization_endpoint": EPIC_SANDBOX_AUTHORIZE_URL,
            "token_endpoint": EPIC_SANDBOX_TOKEN_URL,
            "response_types_supported": ["code"],
            "grant_types_supported": ["authorization_code"],
            "code_challenge_methods_supported": ["S256"],
            "token_endpoint_auth_methods_supported": ["none"],
        },
        "capabilities": [
            "launch-ehr",
            "launch-standalone",
            "client-public",
            "sso-openid-connect",
            "context-ehr-patient",
            "permission-patient",
        ],
        "cds_hooks": {
            "version": "2.0",
            "discovery_endpoint": "/cds-services",
            "services": ["safedose-lasa-check", "safedose-lasa-sign"],
        },
    }


router = APIRouter(prefix="/api/v3/smart", tags=["SMART on FHIR & Epic Sandbox"])


@router.get("/config")
async def get_smart_config_endpoint(
    iss: Optional[str] = Query(default=None, max_length=300, description="Optional FHIR R4 issuer URL"),
) -> Dict[str, Any]:
    """Expose active SMART on FHIR OAuth2 public client metadata for EHR / standalone launch."""
    return get_smart_oauth2_metadata(iss=iss)

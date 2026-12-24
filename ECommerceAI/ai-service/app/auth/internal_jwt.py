"""
Validate short-lived internal JWTs issued by ASP.NET Core.

Why a dedicated secret: the browser access-token key must never be enough
to call the AI service directly. Only the backend knows INTERNAL_AI_JWT_KEY.

Why plain functions (not FastAPI Depends): matches the notebook style used
elsewhere in this service (see check_admin_key in knowledge_routes).
"""

# Cell 1: imports
import logging
from dataclasses import dataclass

import jwt
from fastapi import HTTPException
from jwt import InvalidTokenError

from app import config

logger = logging.getLogger(__name__)

# Claim types written by ECommerce.Infrastructure.Ai.InternalAiTokenService
ROLE_CLAIM = "http://schemas.microsoft.com/ws/2008/06/identity/claims/role"
NAME_ID_CLAIM = "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/nameidentifier"
TOKEN_USE_CLAIM = "token_use"
TOKEN_USE_AI_INTERNAL = "ai_internal"
SERVICE_SUBJECT = "service"


# Cell 2: verified caller identity (never read from the request body)
@dataclass(frozen=True)
class AuthenticatedPrincipal:
    subject: str
    user_id: str | None
    email: str | None
    roles: tuple[str, ...]
    correlation_id: str | None
    is_service: bool

    def has_role(self, role: str) -> bool:
        return any(item.casefold() == role.casefold() for item in self.roles)


# Cell 3: read Bearer token text from the Authorization header
def extract_bearer_token(authorization: str | None) -> str:
    # Step 1: header must exist
    if not authorization or not authorization.strip():
        raise HTTPException(status_code=401, detail="Missing Authorization bearer token.")

    # Step 2: must be "Bearer <token>"
    parts = authorization.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(status_code=401, detail="Authorization header must be Bearer <token>.")

    return parts[1].strip()


# Cell 4: validate signature, issuer, audience, expiry, algorithm, token_use
def decode_internal_token(token: str) -> dict:
    # Step 1: refuse to run when the shared secret is missing
    if not config.INTERNAL_AI_JWT_KEY:
        raise HTTPException(
            status_code=503,
            detail="Internal AI authentication is not configured on the AI service.",
        )

    # Step 2: verify the JWT (signature + standard claims)
    try:
        payload = jwt.decode(
            token,
            config.INTERNAL_AI_JWT_KEY,
            algorithms=[config.INTERNAL_AI_JWT_ALGORITHM],
            audience=config.INTERNAL_AI_JWT_AUDIENCE,
            issuer=config.INTERNAL_AI_JWT_ISSUER,
            options={
                "require": ["exp", "iat", "iss", "aud", "sub"],
            },
        )
    except InvalidTokenError:
        logger.warning("Rejected invalid internal AI JWT")
        raise HTTPException(status_code=401, detail="Invalid or expired internal AI token.") from None

    # Step 3: require our custom token_use claim so browser access tokens cannot be replayed here
    if payload.get(TOKEN_USE_CLAIM) != TOKEN_USE_AI_INTERNAL:
        raise HTTPException(status_code=401, detail="Token is not an internal AI token.")

    return payload


# Cell 5: turn JWT claims into a principal object
def principal_from_payload(payload: dict, correlation_header: str | None) -> AuthenticatedPrincipal:
    subject = str(payload.get("sub") or "").strip()
    roles_raw = payload.get(ROLE_CLAIM, [])
    if isinstance(roles_raw, str):
        roles = (roles_raw,)
    elif isinstance(roles_raw, list):
        roles = tuple(str(role) for role in roles_raw if str(role).strip())
    else:
        roles = ()

    name_id = payload.get(NAME_ID_CLAIM)
    user_id = str(name_id).strip() if name_id else None
    if not user_id and subject and subject != SERVICE_SUBJECT:
        user_id = subject

    email = payload.get("email")
    correlation_id = correlation_header or payload.get("correlation_id")
    is_service = subject == SERVICE_SUBJECT or any(role.casefold() == "service" for role in roles)

    return AuthenticatedPrincipal(
        subject=subject or SERVICE_SUBJECT,
        user_id=None if is_service else user_id,
        email=str(email) if email else None,
        roles=roles,
        correlation_id=str(correlation_id) if correlation_id else None,
        is_service=is_service,
    )


# Cell 6: authorization helpers called at the top of each protected route
def require_internal_principal(
    authorization: str | None,
    x_correlation_id: str | None = None,
) -> AuthenticatedPrincipal:
    token = extract_bearer_token(authorization)
    payload = decode_internal_token(token)
    return principal_from_payload(payload, x_correlation_id)


def require_user_or_admin(
    authorization: str | None,
    x_correlation_id: str | None = None,
) -> AuthenticatedPrincipal:
    resolved = require_internal_principal(authorization, x_correlation_id)
    if resolved.is_service:
        raise HTTPException(status_code=403, detail="A signed-in user is required for this AI endpoint.")
    if not (resolved.has_role("User") or resolved.has_role("Admin")):
        raise HTTPException(status_code=403, detail="User or Admin role is required.")
    if not resolved.user_id:
        raise HTTPException(status_code=401, detail="Internal token is missing a user id.")
    return resolved


def require_admin(
    authorization: str | None,
    x_correlation_id: str | None = None,
) -> AuthenticatedPrincipal:
    resolved = require_internal_principal(authorization, x_correlation_id)
    if not resolved.has_role("Admin"):
        raise HTTPException(status_code=403, detail="Admin role is required.")
    return resolved

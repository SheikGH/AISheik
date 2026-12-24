"""
Internal authentication for the AI service.

ASP.NET Core is the public entry point. This package validates short-lived
internal JWTs that only the backend should mint.
"""

from app.auth.internal_jwt import (
    AuthenticatedPrincipal,
    require_admin,
    require_internal_principal,
    require_user_or_admin,
)

__all__ = [
    "AuthenticatedPrincipal",
    "require_admin",
    "require_internal_principal",
    "require_user_or_admin",
]

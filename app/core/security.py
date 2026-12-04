from __future__ import annotations

from fastapi import HTTPException, Request, status

from rag_common.security import AccessTokenError, decode_access_token
from rag_common.security_principal import (
    PrincipalClaimsError,
    RequestPrincipal,
    principal_from_claims,
)


def get_current_principal(request: Request) -> RequestPrincipal:
    """Verify the bearer token again inside the service, even behind Kong."""
    authorization = request.headers.get("Authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Bearer access token is required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        return principal_from_claims(decode_access_token(token.strip()))
    except (AccessTokenError, PrincipalClaimsError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from None
    except RuntimeError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="JWT verification key is not configured",
        ) from None

from __future__ import annotations

import os

import asyncpg
from fastapi import HTTPException


def _database_url() -> str:
    value = os.getenv("DATABASE_ADMIN_URL", "").strip()
    if value.startswith("postgresql+asyncpg://"):
        value = value.replace("postgresql+asyncpg://", "postgresql://", 1)
    if not value.startswith("postgresql://"):
        raise HTTPException(status_code=503, detail="Document registry database is not configured")
    return value


async def validate_upload_access(
    *, tenant_id: str, user_id: str, customer_id: str | None,
) -> None:
    """Recheck membership/customer grants online before creating source objects or jobs.

    Access JWTs remain short-lived and stateless in Generation. Upload is a
    write operation, so it additionally checks live Membership and Customer
    state to avoid accepting a stale Customer grant after an admin revokes it.
    """
    if not tenant_id or not user_id or not user_id.isascii() or not user_id.isdecimal():
        raise HTTPException(status_code=401, detail="A valid tenant membership is required")

    connection = None
    try:
        connection = await asyncpg.connect(_database_url(), timeout=5)
        membership = await connection.fetchrow(
            """
            SELECT m.id AS membership_id, m.is_active AS membership_active,
                   t.is_active AS tenant_active
            FROM tenant_memberships AS m
            JOIN tenants AS t ON t.id = m.tenant_id
            WHERE m.tenant_id = $1 AND m.user_id = $2::integer
            """,
            tenant_id, int(user_id),
        )
        if membership is None or not membership["tenant_active"] or not membership["membership_active"]:
            raise HTTPException(status_code=403, detail="Active tenant membership is required for upload")

        if customer_id is not None:
            allowed = await connection.fetchval(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM membership_customer_access AS grant_row
                    JOIN customers AS customer
                      ON customer.tenant_id = grant_row.tenant_id
                     AND customer.id = grant_row.customer_id
                    WHERE grant_row.tenant_id = $1
                      AND grant_row.membership_id = $2
                      AND grant_row.customer_id = $3
                      AND customer.is_active IS TRUE
                )
                """,
                tenant_id, membership["membership_id"], customer_id,
            )
            if allowed is not True:
                raise HTTPException(
                    status_code=403,
                    detail="Customer access is no longer active for this membership",
                )
    except HTTPException:
        raise
    except (asyncpg.PostgresError, OSError, TimeoutError):
        raise HTTPException(status_code=503, detail="Could not verify live upload authorization") from None
    finally:
        if connection is not None:
            await connection.close()

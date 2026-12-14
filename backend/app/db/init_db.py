"""Standalone script to create all SQLAlchemy tables in Neon PostgreSQL."""

from __future__ import annotations

import asyncio

from app.core.config import get_settings
from app.db.database import DatabaseManager


async def main() -> None:
    settings = get_settings()
    db = DatabaseManager(settings.NEON_DATABASE_URL)
    await db.connect(auto_create_tables=True)
    await db.close()


if __name__ == "__main__":
    asyncio.run(main())

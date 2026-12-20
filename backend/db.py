"""Graceful Neon PostgreSQL connection helper for Subspatia backend."""

from __future__ import annotations

import logging
import os
from typing import Optional

import psycopg2
from psycopg2.extensions import connection as PgConnection

logger = logging.getLogger("subspatia.db")

_PLACEHOLDER_MARKERS = (
    "ep-example.us-east-2.aws.neon.tech",
    "user:password@",
)


def _is_valid_dsn(dsn: str) -> bool:
    cleaned = dsn.strip()
    if not cleaned:
        return False
    return not any(marker in cleaned for marker in _PLACEHOLDER_MARKERS)


class Database:
    """Thin optional psycopg2 wrapper that degrades cleanly when DATABASE_URL is absent."""

    def __init__(self, dsn: Optional[str] = None) -> None:
        self._explicit_dsn = dsn
        self._conn: Optional[PgConnection] = None
        self._connected: bool = False

    def connect(self) -> bool:
        """Attempt to connect to PostgreSQL. Never raises on missing/unreachable DB."""
        dsn = (
            self._explicit_dsn
            if self._explicit_dsn is not None
            else os.getenv("DATABASE_URL", "")
        )
        if not _is_valid_dsn(dsn):
            logger.info("DATABASE_URL not configured; running with db_connected=false.")
            self._connected = False
            self._conn = None
            return False

        try:
            conn = psycopg2.connect(dsn, connect_timeout=3)
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
                cur.fetchone()
            self._conn = conn
            self._connected = True
            logger.info("Connected to Neon PostgreSQL.")
            return True
        except Exception as exc:
            logger.warning("Database unavailable (%s); continuing with db_connected=false.", exc)
            self._conn = None
            self._connected = False
            return False

    def is_connected(self) -> bool:
        if not self._connected or self._conn is None:
            return False
        if self._conn.closed:
            self._connected = False
            return False
        return True

    def close(self) -> None:
        if self._conn is not None and not self._conn.closed:
            try:
                self._conn.close()
            except Exception:
                pass
        self._conn = None
        self._connected = False

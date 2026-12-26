"""Read-only startup health and diagnostics checks for PayAssist."""

from __future__ import annotations

import logging
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from payassist.database import DEFAULT_DB_PATH, DatabaseError, connect
from payassist.policies import DEFAULT_POLICIES_DIR

HealthStatus = Literal["healthy", "degraded", "unhealthy"]


@dataclass(frozen=True, slots=True)
class ComponentHealth:
    """Health status for a single PayAssist subsystem."""

    name: str
    status: HealthStatus
    message: str


@dataclass(frozen=True, slots=True)
class SystemHealth:
    """Aggregated read-only health report for PayAssist."""

    overall_status: HealthStatus
    components: tuple[ComponentHealth, ...]


def _check_database(
    conn: sqlite3.Connection | None,
    db_path: str | Path | None,
) -> ComponentHealth:
    """Verify SQLite connectivity with a read-only SELECT 1."""
    owned_conn: sqlite3.Connection | None = None
    try:
        target_conn = conn
        if target_conn is None:
            owned_conn = connect(db_path if db_path is not None else DEFAULT_DB_PATH)
            target_conn = owned_conn
        row = target_conn.execute("SELECT 1").fetchone()
        if row is None:
            return ComponentHealth(
                name="database",
                status="unhealthy",
                message="Database connectivity check failed.",
            )
        return ComponentHealth(
            name="database",
            status="healthy",
            message="SQLite connection is ready.",
        )
    except (sqlite3.Error, DatabaseError, OSError, ValueError):
        return ComponentHealth(
            name="database",
            status="unhealthy",
            message="Database connectivity check failed.",
        )
    finally:
        if owned_conn is not None:
            try:
                owned_conn.close()
            except sqlite3.Error:
                pass


def _check_policies(policies_dir: str | Path | None) -> ComponentHealth:
    """Verify that the local Markdown policy directory is readable."""
    target_dir = Path(policies_dir) if policies_dir is not None else DEFAULT_POLICIES_DIR
    try:
        if not target_dir.is_dir() or not os.access(target_dir, os.R_OK):
            return ComponentHealth(
                name="policies",
                status="degraded",
                message="Policy documents are unavailable.",
            )
        has_markdown = any(p.is_file() and os.access(p, os.R_OK) for p in target_dir.glob("*.md"))
        if not has_markdown:
            return ComponentHealth(
                name="policies",
                status="degraded",
                message="Policy documents are unavailable.",
            )
        return ComponentHealth(
            name="policies",
            status="healthy",
            message="Policy knowledge base is readable.",
        )
    except OSError:
        return ComponentHealth(
            name="policies",
            status="degraded",
            message="Policy documents are unavailable.",
        )


def _check_gemini(gemini_key_configured: bool | None) -> ComponentHealth:
    """Check whether a Gemini API key is configured without making network calls."""
    if gemini_key_configured is None:
        configured = bool((os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip())
    else:
        configured = bool(gemini_key_configured)

    if configured:
        return ComponentHealth(
            name="gemini",
            status="healthy",
            message="Gemini API key is configured.",
        )
    return ComponentHealth(
        name="gemini",
        status="degraded",
        message="Gemini API key is not configured; AI Chat requires a key.",
    )


def _check_logging() -> ComponentHealth:
    """Verify that the PayAssist logger hierarchy has been initialized."""
    app_logger = logging.getLogger("payassist")
    if app_logger.handlers:
        return ComponentHealth(
            name="logging",
            status="healthy",
            message="Sanitized application logging is active.",
        )
    return ComponentHealth(
        name="logging",
        status="degraded",
        message="Application logging is not initialized.",
    )


def check_system_health(
    conn: sqlite3.Connection | None = None,
    *,
    db_path: str | Path | None = None,
    policies_dir: str | Path | None = None,
    gemini_key_configured: bool | None = None,
) -> SystemHealth:
    """Run read-only startup health checks across PayAssist subsystems."""
    components = (
        _check_database(conn, db_path),
        _check_policies(policies_dir),
        _check_gemini(gemini_key_configured),
        _check_logging(),
    )

    statuses = {c.status for c in components}
    if "unhealthy" in statuses:
        overall: HealthStatus = "unhealthy"
    elif "degraded" in statuses:
        overall = "degraded"
    else:
        overall = "healthy"

    return SystemHealth(overall_status=overall, components=components)

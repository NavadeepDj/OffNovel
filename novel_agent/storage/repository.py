from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from novel_agent.models import NovelRecord


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StorageRepository:
    """Async repository supporting SQLite (default) and PostgreSQL/Supabase."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self._is_postgres = database_url.startswith(("postgresql://", "postgres://"))
        self._sqlite_conn: sqlite3.Connection | None = None
        self._pg_conn: Any = None
        self._lock = asyncio.Lock()

    def _connect_sync(self) -> None:
        if self._is_postgres:
            import psycopg
            from psycopg.rows import dict_row

            self._pg_conn = psycopg.connect(
                self.database_url, row_factory=dict_row, autocommit=True
            )
            return

        if self.database_url == "sqlite:///:memory:":
            db_path = ":memory:"
        elif self.database_url.startswith("sqlite:///"):
            db_path = self.database_url.removeprefix("sqlite:///")
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        else:
            db_path = self.database_url
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        self._sqlite_conn = conn

    def _exec_sync(self, sql: str, params: tuple[Any, ...] = (), fetch: str = "none") -> Any:
        if self._is_postgres:
            pg_sql = sql.replace("?", "%s")
            with self._pg_conn.cursor() as cur:
                cur.execute(pg_sql, params)
                if fetch == "one":
                    return cur.fetchone()
                if fetch == "all":
                    return cur.fetchall()
                return None

        assert self._sqlite_conn is not None
        cur = self._sqlite_conn.cursor()
        cur.execute(sql, params)
        if fetch == "one":
            row = cur.fetchone()
            return dict(row) if row is not None else None
        if fetch == "all":
            return [dict(r) for r in cur.fetchall()]
        self._sqlite_conn.commit()
        return None

    async def _run(self, fn: Any, *args: Any) -> Any:
        async with self._lock:
            return await asyncio.to_thread(fn, *args)

    async def init(self) -> None:
        """Connect to the configured database and ensure required tables and singleton state exist."""
        await self._run(self._connect_sync)
        pk_auto = "SERIAL PRIMARY KEY" if self._is_postgres else "INTEGER PRIMARY KEY AUTOINCREMENT"
        statements = [
            """
            CREATE TABLE IF NOT EXISTS novels (
                slug TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                url TEXT NOT NULL,
                last_chapter INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS user_state (
                id INTEGER PRIMARY KEY,
                active_novel_slug TEXT,
                pending_context_json TEXT,
                updated_at TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS download_history (
                id {pk_auto},
                novel_slug TEXT NOT NULL,
                start_chapter INTEGER NOT NULL,
                end_chapter INTEGER NOT NULL,
                chapter_count INTEGER NOT NULL,
                provider_used TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS ai_usage_history (
                id {pk_auto},
                request_type TEXT NOT NULL,
                usage_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
        ]
        for stmt in statements:
            await self._run(self._exec_sync, stmt)

        row = await self._run(self._exec_sync, "SELECT id FROM user_state WHERE id = 1", (), "one")
        if row is None:
            await self._run(
                self._exec_sync,
                "INSERT INTO user_state (id, active_novel_slug, pending_context_json, updated_at) VALUES (1, NULL, NULL, ?)",
                (_utc_now(),),
            )

    async def log_ai_usage(self, request_type: str, usage: dict[str, Any]) -> None:
        await self._run(
            self._exec_sync,
            "INSERT INTO ai_usage_history (request_type, usage_json, created_at) VALUES (?, ?, ?)",
            (request_type, json.dumps(usage), _utc_now()),
        )

    async def upsert_novel(
        self,
        slug: str,
        title: str,
        url: str,
        last_chapter: int | None = None,
    ) -> NovelRecord:
        """Insert or update a tracked novel record, preserving existing progress if omitted."""
        existing = await self.get_novel(slug)
        chapter_val = (
            last_chapter if last_chapter is not None else (existing.last_chapter if existing else 0)
        )
        now = _utc_now()
        if existing is None:
            await self._run(
                self._exec_sync,
                "INSERT INTO novels (slug, title, url, last_chapter, updated_at) VALUES (?, ?, ?, ?, ?)",
                (slug, title, url, chapter_val, now),
            )
        else:
            await self._run(
                self._exec_sync,
                "UPDATE novels SET title = ?, url = ?, last_chapter = ?, updated_at = ? WHERE slug = ?",
                (title, url, chapter_val, now, slug),
            )
        return NovelRecord(slug=slug, title=title, url=url, last_chapter=chapter_val, updated_at=now)

    async def get_novel(self, slug: str) -> NovelRecord | None:
        """Fetch a novel record by slug, or return None if not found."""
        row = await self._run(
            self._exec_sync,
            "SELECT slug, title, url, last_chapter, updated_at FROM novels WHERE slug = ?",
            (slug,),
            "one",
        )
        return NovelRecord(**row) if row else None

    async def list_novels(self) -> list[NovelRecord]:
        """List all tracked novels ordered by most recently updated."""
        rows = await self._run(
            self._exec_sync,
            "SELECT slug, title, url, last_chapter, updated_at FROM novels ORDER BY updated_at DESC",
            (),
            "all",
        )
        return [NovelRecord(**r) for r in rows]

    async def set_active_novel(self, slug: str) -> None:
        """Set the currently active novel slug in user state."""
        await self._run(
            self._exec_sync,
            "UPDATE user_state SET active_novel_slug = ?, updated_at = ? WHERE id = 1",
            (slug, _utc_now()),
        )

    async def get_active_novel(self) -> NovelRecord | None:
        """Return the currently active novel record, or None if unset."""
        state = await self._run(
            self._exec_sync,
            "SELECT active_novel_slug FROM user_state WHERE id = 1",
            (),
            "one",
        )
        if not state or not state["active_novel_slug"]:
            return None
        return await self.get_novel(state["active_novel_slug"])

    async def update_progress(self, slug: str, last_chapter: int) -> NovelRecord | None:
        """Update the last downloaded chapter for an existing novel."""
        existing = await self.get_novel(slug)
        if existing is None:
            return None
        now = _utc_now()
        await self._run(
            self._exec_sync,
            "UPDATE novels SET last_chapter = ?, updated_at = ? WHERE slug = ?",
            (last_chapter, now, slug),
        )
        return NovelRecord(
            slug=existing.slug,
            title=existing.title,
            url=existing.url,
            last_chapter=last_chapter,
            updated_at=now,
        )

    async def set_pending_context(self, context: dict[str, Any] | None) -> None:
        """Persist or clear pending disambiguation/confirmation context JSON."""
        payload = json.dumps(context) if context is not None else None
        await self._run(
            self._exec_sync,
            "UPDATE user_state SET pending_context_json = ?, updated_at = ? WHERE id = 1",
            (payload, _utc_now()),
        )

    async def get_pending_context(self) -> dict[str, Any] | None:
        """Retrieve the pending disambiguation/confirmation context, or None if empty."""
        row = await self._run(
            self._exec_sync,
            "SELECT pending_context_json FROM user_state WHERE id = 1",
            (),
            "one",
        )
        if not row or not row["pending_context_json"]:
            return None
        return json.loads(row["pending_context_json"])

    async def log_download(
        self,
        novel_slug: str,
        start_chapter: int,
        end_chapter: int,
        chapter_count: int,
        provider_used: str,
    ) -> None:
        """Record a completed download batch in download_history."""
        await self._run(
            self._exec_sync,
            """
            INSERT INTO download_history (novel_slug, start_chapter, end_chapter, chapter_count, provider_used, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (novel_slug, start_chapter, end_chapter, chapter_count, provider_used, _utc_now()),
        )

    async def list_downloads(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent download history entries ordered newest first."""
        return await self._run(
            self._exec_sync,
            """
            SELECT id, novel_slug, start_chapter, end_chapter, chapter_count, provider_used, created_at
            FROM download_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
            "all",
        )

    async def close(self) -> None:
        """Close the active database connection if open."""

        def _close_sync() -> None:
            if self._sqlite_conn is not None:
                self._sqlite_conn.close()
                self._sqlite_conn = None
            if self._pg_conn is not None:
                self._pg_conn.close()
                self._pg_conn = None

        await self._run(_close_sync)

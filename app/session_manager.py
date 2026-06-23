"""
Session manager with Supabase-backed conversation memory.

Each session stores its message history in a Supabase table so memory
survives process restarts and scales across multiple workers.

Required Supabase table (run once in the SQL editor):

    create table if not exists conversation_history (
        id            bigserial primary key,
        session_id    text      not null,
        role          text      not null,   -- 'human' or 'ai'
        content       text      not null,
        created_at    timestamptz default now()
    );
    create index on conversation_history (session_id, created_at);

If SUPABASE_URL / SUPABASE_SERVICE_KEY are not configured the manager falls
back to pure in-process dicts so local dev works without Supabase.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from .config import Settings

logger = logging.getLogger(__name__)


class SessionManager:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: Any = None
        self._fallback: dict[str, list[dict[str, str]]] = defaultdict(list)
        self._use_supabase = bool(settings.supabase_url and settings.supabase_key)

        if self._use_supabase:
            try:
                from supabase import create_client  # type: ignore

                self._client = create_client(
                    settings.supabase_url, settings.supabase_key
                )
                logger.info("Supabase session memory initialised.")
            except Exception as exc:  # pragma: no cover
                logger.warning(
                    "Could not connect to Supabase (%s). "
                    "Falling back to in-process memory.",
                    exc,
                )
                self._use_supabase = False

    # ── public API ────────────────────────────────────────────────────────────

    def get_history(self, session_id: str) -> list[BaseMessage]:
        rows = self._load_rows(session_id)
        messages: list[BaseMessage] = []
        for row in rows:
            if row["role"] == "human":
                messages.append(HumanMessage(content=row["content"]))
            else:
                messages.append(AIMessage(content=row["content"]))
        return messages

    def add_user_message(self, session_id: str, content: str) -> None:
        self._append_row(session_id, "human", content)

    def add_ai_message(self, session_id: str, content: str) -> None:
        self._append_row(session_id, "ai", content)

    def format_history_str(self, session_id: str) -> str:
        rows = self._load_rows(session_id)
        if not rows:
            return ""
        lines = [f"{r['role'].upper()}: {r['content']}" for r in rows]
        return "\n".join(lines)

    def reset(self, session_id: str) -> None:
        if self._use_supabase and self._client:
            try:
                (
                    self._client.table(self._settings.supabase_table)
                    .delete()
                    .eq("session_id", session_id)
                    .execute()
                )
                return
            except Exception as exc:
                logger.warning("Supabase reset failed: %s", exc)
        self._fallback.pop(session_id, None)

    def list_sessions(self) -> list[str]:
        if self._use_supabase and self._client:
            try:
                result = (
                    self._client.table(self._settings.supabase_table)
                    .select("session_id")
                    .execute()
                )
                return list({r["session_id"] for r in result.data})
            except Exception as exc:
                logger.warning("Supabase list_sessions failed: %s", exc)
        return list(self._fallback.keys())

    # ── internal helpers ──────────────────────────────────────────────────────

    def _load_rows(self, session_id: str) -> list[dict[str, str]]:
        if self._use_supabase and self._client:
            try:
                result = (
                    self._client.table(self._settings.supabase_table)
                    .select("role, content")
                    .eq("session_id", session_id)
                    .order("created_at")
                    .execute()
                )
                return result.data or []
            except Exception as exc:
                logger.warning("Supabase load_rows failed: %s", exc)
        return self._fallback[session_id]

    def _append_row(self, session_id: str, role: str, content: str) -> None:
        if self._use_supabase and self._client:
            try:
                (
                    self._client.table(self._settings.supabase_table)
                    .insert(
                        {
                            "session_id": session_id,
                            "role": role,
                            "content": content,
                        }
                    )
                    .execute()
                )
                return
            except Exception as exc:
                logger.warning("Supabase append_row failed: %s", exc)
        self._fallback[session_id].append({"role": role, "content": content})

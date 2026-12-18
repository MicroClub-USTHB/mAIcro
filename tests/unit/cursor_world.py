"""
An in-memory Discord channel + Qdrant store for testing the ingestion cursor.

`World.install(monkeypatch)` replaces the network and storage edges of
`core.ingestion` and `core.discord_listener` with fakes that follow the real
contracts (`after=` returns the oldest IDs above any snowflake, IDs grow with
time), and can fail at random like a real Qdrant or embedding API.
"""

from __future__ import annotations

import asyncio
import random

from core import discord_listener, ingestion

CHANNEL = "123456789"  # matches DISCORD_CHANNEL_IDS in tests/conftest.py
WATCHED = {CHANNEL}


class StoreDown(RuntimeError):
    pass


class World:
    def __init__(self, seed: int = 0, page_size: int = 3):
        self.rng = random.Random(seed)
        self.page_size = page_size
        self.discord: dict[int, dict] = {}  # live messages in the channel
        self.next_id = 1000
        self.store: dict[str, str] = {}  # message_id -> page_content in Qdrant
        self.cursor: str | None = None
        self.fail_rate = 0.0  # chance that a store or cursor write fails
        self.yield_in_fetch = False  # let other tasks run mid-sync

    # -- building the channel ------------------------------------------------

    def post(self, content: str = "hello", embeds: list[dict] | None = None) -> dict:
        self.next_id += self.rng.randint(1, 5)  # snowflakes grow, with gaps
        msg = {
            "id": str(self.next_id),
            "channel_id": CHANNEL,
            "content": content,
            "author": {"username": "alice"},
            "timestamp": "2026-12-18T10:00:00+00:00",
            "embeds": embeds or [],
        }
        self.discord[self.next_id] = msg
        return dict(msg)

    def ingest_now(self, msg: dict) -> None:
        """Mark a message as already stored and move the cursor to it."""
        docs = ingestion._docs_from_discord_messages([msg], CHANNEL)
        if docs:
            self.store[msg["id"]] = docs[0].page_content
        self.cursor = msg["id"]

    # -- fakes ----------------------------------------------------------------

    def _maybe_fail(self) -> None:
        if self.fail_rate and self.rng.random() < self.fail_rate:
            raise StoreDown("store unavailable")

    async def fetch_messages_page(self, bot_token, channel_id, after, limit=None):
        if self.yield_in_fetch:
            await asyncio.sleep(0)
        ids = sorted(i for i in self.discord if i > int(after))[: self.page_size]
        return [dict(self.discord[i]) for i in ids]

    async def fetch_message_by_id(self, bot_token, channel_id, message_id):
        msg = self.discord.get(int(message_id))
        return dict(msg) if msg else None

    def ingest_documents(self, docs, filter_duplicates=True, ids=None):
        written = 0
        for doc in docs:
            self._maybe_fail()  # can fail part-way through a page
            mid = doc.metadata["message_id"]
            if filter_duplicates and mid in self.store:
                continue
            self.store[mid] = doc.page_content
            written += 1
        return written

    def get_cursor(self, channel_id):
        return self.cursor

    def set_cursor(self, channel_id, message_id):
        self._maybe_fail()
        self.cursor = message_id

    def delete_from_store(self, channel_id, message_id):
        return 1 if self.store.pop(str(message_id), None) is not None else 0

    def update_in_store(self, message, channel_id):
        docs = ingestion._docs_from_discord_messages([message], channel_id)
        if not docs:
            self.store.pop(str(message["id"]), None)
            return 0
        self.store[str(message["id"])] = docs[0].page_content
        return 1

    def install(self, monkeypatch) -> "World":
        monkeypatch.setattr(ingestion, "PAGE_SIZE", self.page_size)
        monkeypatch.setattr(ingestion, "fetch_messages_page", self.fetch_messages_page)
        monkeypatch.setattr(ingestion, "ingest_documents", self.ingest_documents)
        monkeypatch.setattr(ingestion, "get_last_ingested_message_id", self.get_cursor)
        monkeypatch.setattr(
            ingestion, "update_last_ingested_message_id", self.set_cursor
        )
        monkeypatch.setattr(
            discord_listener, "delete_message_from_store", self.delete_from_store
        )
        monkeypatch.setattr(
            discord_listener, "update_message_in_store", self.update_in_store
        )
        monkeypatch.setattr(
            discord_listener, "fetch_message_by_id", self.fetch_message_by_id
        )
        return self

    # -- the rule ---------------------------------------------------------------

    def expected(self) -> dict[str, str]:
        """What Qdrant must hold once fully synced: every live message with text."""
        out = {}
        for msg in self.discord.values():
            docs = ingestion._docs_from_discord_messages([msg], CHANNEL)
            if docs:
                out[msg["id"]] = docs[0].page_content
        return out

    def check_invariant(self) -> None:
        """Every live message with text and ID <= cursor must be in the store."""
        if self.cursor is None:
            return
        cursor = int(self.cursor)
        missing = [
            mid
            for mid in self.expected()
            if int(mid) <= cursor and mid not in self.store
        ]
        assert not missing, (
            f"messages at or below cursor {cursor} missing from store: {missing}"
        )

"""
Unit tests for discord_listener.handle_message_create and handle_message_delete.

We test the dict-based handler in isolation — no real Discord connection or
Qdrant needed.  The discord.py import only happens inside run_discord_listener(),
so these tests work without discord.py installed.
"""

import asyncio
from unittest.mock import MagicMock


from core import discord_listener


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

WATCHED = {"111111111111111111", "222222222222222222"}

VALID_MESSAGE = {
    "id": "999",
    "channel_id": "111111111111111111",
    "content": "New sprint kick-off tomorrow at 10am",
    "author": {"username": "alice"},
    "timestamp": "2026-03-15T09:00:00+00:00",
    "embeds": [],
}


# ---------------------------------------------------------------------------
# handle_message_create — triggers a channel sync, never writes the cursor
# ---------------------------------------------------------------------------


def test_handle_message_create_ignores_wrong_channel(monkeypatch):
    """Messages in unwatched channels must not trigger a sync."""
    synced = []

    async def fake_request_sync(channel_id):
        synced.append(channel_id)

    monkeypatch.setattr(discord_listener, "request_sync", fake_request_sync)

    asyncio.run(
        discord_listener.handle_message_create(
            {**VALID_MESSAGE, "channel_id": "999999999999999999"},
            WATCHED,
        )
    )

    assert synced == []


def test_handle_message_create_requests_channel_sync(monkeypatch):
    """A message in a watched channel syncs that channel from its cursor."""
    synced = []

    async def fake_request_sync(channel_id):
        synced.append(channel_id)

    monkeypatch.setattr(discord_listener, "request_sync", fake_request_sync)

    asyncio.run(discord_listener.handle_message_create(VALID_MESSAGE, WATCHED))

    assert synced == ["111111111111111111"]


# ---------------------------------------------------------------------------
# _message_to_dict — shape contract
# ---------------------------------------------------------------------------


def test_message_to_dict_produces_expected_shape():
    """_message_to_dict must produce the same dict shape as the REST API returns."""
    from datetime import datetime, timezone

    # Build a minimal fake discord.Message-like object using MagicMock
    embed = MagicMock()
    embed.title = "Agenda"
    embed.description = "Sprint review"

    msg = MagicMock()
    msg.id = 123456789
    msg.channel.id = 111111111111111111
    msg.content = "Hello world"
    msg.author.name = "bob"
    msg.created_at = datetime(2026, 3, 15, 9, 0, 0, tzinfo=timezone.utc)
    msg.embeds = [embed]

    result = discord_listener._message_to_dict(msg)

    assert result == {
        "id": "123456789",
        "channel_id": "111111111111111111",
        "content": "Hello world",
        "author": {"username": "bob"},
        "timestamp": "2026-03-15T09:00:00+00:00",
        "embeds": [{"title": "Agenda", "description": "Sprint review"}],
    }


# ---------------------------------------------------------------------------
# run_discord_listener — guard clauses
# ---------------------------------------------------------------------------


def test_run_discord_listener_returns_early_without_token(caplog):
    """Missing token must log an error and return without connecting."""
    import logging

    with caplog.at_level(logging.ERROR, logger="core.discord_listener"):
        asyncio.run(discord_listener.run_discord_listener("", ["111"]))
    assert any("DISCORD_BOT_TOKEN" in r.message for r in caplog.records)


def test_run_discord_listener_returns_early_without_channels(caplog):
    """Missing channel list must log an error and return without connecting."""
    import logging

    with caplog.at_level(logging.ERROR, logger="core.discord_listener"):
        asyncio.run(discord_listener.run_discord_listener("some-token", []))
    assert any("No channel IDs" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# handle_message_delete
# ---------------------------------------------------------------------------


def test_handle_message_delete_removes_point(monkeypatch):
    """Deleting a message must remove the corresponding Qdrant point."""
    deleted = []

    def fake_delete(channel_id, message_id):
        deleted.append((channel_id, message_id))
        return 1

    monkeypatch.setattr(discord_listener, "delete_message_from_store", fake_delete)

    asyncio.run(
        discord_listener.handle_message_delete(
            {"channel_id": "111111111111111111", "id": "999"},
            WATCHED,
        )
    )

    assert deleted == [("111111111111111111", "999")]


def test_handle_message_delete_ignores_wrong_channel(monkeypatch):
    """Messages in unwatched channels must not trigger deletion."""
    called = []
    monkeypatch.setattr(
        discord_listener, "delete_message_from_store", lambda *a: called.append(a) or 0
    )

    asyncio.run(
        discord_listener.handle_message_delete(
            {"channel_id": "999999999999999999", "id": "999"},
            WATCHED,
        )
    )

    assert called == []


# Deleting the cursor message, and every other cursor case, is covered in
# test_cursor_invariant.py.

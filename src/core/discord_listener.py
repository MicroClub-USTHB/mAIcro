"""
Discord Gateway listener — real-time ingestion via discord.py.
Uses discord.Client to connect to the Discord Gateway.

Gateway events never move the ingestion cursor. A new message, a reconnect or a
resume asks for a channel sync (`core.ingestion.request_sync`), which fetches
everything after the cursor from the REST API. A dropped or failed event
therefore cannot leave a gap behind the cursor. See `core.ingestion` for the
full rule.
"""

from __future__ import annotations

import asyncio
import logging

from core.config import settings
from core.discord_fetcher import fetch_message_by_id
from core.ingestion import (
    channel_lock,
    delete_message_from_store,
    request_sync,
    update_message_in_store,
)

logger = logging.getLogger(__name__)


async def handle_message_create(message: dict, channel_ids: set[str]) -> None:
    """
    Process a MESSAGE_CREATE payload (plain dict) by syncing its channel.

    The sync fetches this message and anything before it that was missed (gateway
    gaps, earlier failures), and moves the cursor only once they are stored.
    """
    channel_id = message.get("channel_id", "")
    if channel_id not in channel_ids:
        return
    await request_sync(channel_id)


async def handle_message_delete(payload: dict, channel_ids: set[str]) -> None:
    """
    Process a MESSAGE_DELETE payload (plain dict).

    Expected keys: channel_id, id (message_id).
    Deletes the corresponding Qdrant point(s) if the channel is watched. The
    cursor is left alone even if it is this message's ID: `after=<deleted id>`
    still works, and moving the cursor here could skip messages not yet ingested.
    Exposed at module level so unit tests can call it without a real Discord client.
    """
    channel_id = payload.get("channel_id", "")
    if channel_id not in channel_ids:
        return

    message_id = payload.get("id", "")
    if not message_id:
        return

    async with channel_lock(channel_id):
        n = await asyncio.to_thread(delete_message_from_store, channel_id, message_id)
    logger.info(
        "[listener] deleted %d point(s) for message_id=%s channel=%s",
        n,
        message_id,
        channel_id,
    )


async def handle_bulk_message_delete(payload: dict, channel_ids: set[str]) -> None:
    """Process a MESSAGE_DELETE_BULK payload: keys channel_id, ids (message IDs)."""
    channel_id = payload.get("channel_id", "")
    for message_id in payload.get("ids", []):
        await handle_message_delete(
            {"channel_id": channel_id, "id": message_id}, channel_ids
        )


async def handle_message_update(payload: dict, channel_ids: set[str]) -> None:
    """
    Process a MESSAGE_UPDATE payload (plain dict).

    Expected keys: channel_id, id, content (plus optional author / embeds).
    Writes the new content, then removes the old version.
    If the payload has no `content` key (Discord can send partial updates, such as
    an embed being unfurled), the full message is fetched first: treating a
    missing key as empty text would delete the message from the store.
    Exposed at module level for unit-test access.
    """
    channel_id = payload.get("channel_id", "")
    if channel_id not in channel_ids:
        return

    if "content" not in payload:
        fetched = await fetch_message_by_id(
            bot_token=settings.DISCORD_BOT_TOKEN,
            channel_id=channel_id,
            message_id=payload.get("id", ""),
        )
        if fetched is None:
            logger.debug(
                "[listener] partial MESSAGE_UPDATE for deleted message_id=%s, ignoring",
                payload.get("id"),
            )
            return
        payload = {**fetched, "channel_id": channel_id}

    async with channel_lock(channel_id):
        count = await asyncio.to_thread(update_message_in_store, payload, channel_id)
    if count:
        logger.info(
            "[listener] updated message_id=%s in channel %s (%d doc(s))",
            payload.get("id"),
            channel_id,
            count,
        )
    else:
        logger.debug(
            "[listener] MESSAGE_UPDATE for message_id=%s had no indexable content — old point(s) removed",
            payload.get("id"),
        )


def _message_to_dict(msg) -> dict:

    return {
        "id": str(msg.id),
        "channel_id": str(msg.channel.id),
        "content": msg.content,
        "author": {"username": msg.author.name},
        "timestamp": msg.created_at.isoformat(),
        "embeds": [
            {
                "title": e.title or "",
                "description": e.description or "",
            }
            for e in msg.embeds
        ],
    }


async def run_discord_listener(bot_token: str, channel_ids: list[str]) -> None:
    """
    Connect to Discord via discord.py and listen for new messages forever.
    """
    if not bot_token:
        logger.error(
            "[listener] DISCORD_BOT_TOKEN is not set — listener will not start"
        )
        return
    if not channel_ids:
        logger.error("[listener] No channel IDs configured — listener will not start")
        return

    try:
        import discord
    except ImportError:
        logger.error(
            "[listener] discord.py is not installed. "
            "Add 'discord.py>=2.4.0' to your dependencies and reinstall."
        )
        return

    watched: set[str] = set(channel_ids)
    intents = discord.Intents(guilds=True, guild_messages=True, message_content=True)

    MAX_RETRIES = 10
    BASE_DELAY = 5.0
    MAX_DELAY = 60.0

    for attempt in range(1, MAX_RETRIES + 1):
        client = discord.Client(intents=intents)
        _register_handlers(client, watched)
        try:
            await client.start(bot_token)
            break  # clean exit (shouldn't normally happen)
        except discord.LoginFailure:
            logger.error(
                "[listener] Invalid Discord bot token (LoginFailure) — will not retry"
            )
            return
        except Exception as exc:
            delay = min(BASE_DELAY * 2 ** (attempt - 1), MAX_DELAY)
            logger.warning(
                "[listener] Disconnected (attempt %d/%d): %s. Retrying in %.0fs…",
                attempt,
                MAX_RETRIES,
                exc,
                delay,
            )
            try:
                await client.close()
            except Exception:
                pass
            await asyncio.sleep(delay)
    else:
        logger.error(
            "[listener] Exhausted %d reconnect attempts — giving up.", MAX_RETRIES
        )


def _register_handlers(client, watched: set[str]) -> None:
    """Attach the gateway event handlers to a discord.Client."""

    def sync_all() -> None:
        # Messages sent while the gateway was down produce no events; a sync
        # from the cursor picks them up.
        for channel_id in watched:
            asyncio.create_task(request_sync(channel_id))

    @client.event
    async def on_ready() -> None:
        logger.info(
            "[listener] READY — logged in as %s (id=%s)", client.user, client.user.id
        )
        sync_all()

    @client.event
    async def on_resumed() -> None:
        logger.info("[listener] session resumed, syncing channels")
        sync_all()

    @client.event
    async def on_message(msg) -> None:
        if msg.author.bot:
            return
        channel_id = str(msg.channel.id)
        logger.debug(
            "[listener] MESSAGE_CREATE channel=%s content=%r",
            channel_id,
            (msg.content or "")[:80],
        )
        await handle_message_create(_message_to_dict(msg), watched)

    @client.event
    async def on_raw_message_delete(payload) -> None:
        channel_id = str(payload.channel_id)
        message_id = str(payload.message_id)
        logger.debug(
            "[listener] MESSAGE_DELETE channel=%s message_id=%s", channel_id, message_id
        )
        await handle_message_delete(
            {"channel_id": channel_id, "id": message_id}, watched
        )

    @client.event
    async def on_raw_bulk_message_delete(payload) -> None:
        channel_id = str(payload.channel_id)
        ids = [str(i) for i in payload.message_ids]
        logger.debug(
            "[listener] MESSAGE_DELETE_BULK channel=%s count=%d", channel_id, len(ids)
        )
        await handle_bulk_message_delete(
            {"channel_id": channel_id, "ids": ids}, watched
        )

    @client.event
    async def on_raw_message_edit(payload) -> None:
        data: dict = payload.data
        channel_id = str(payload.channel_id)
        message_id = str(payload.message_id)
        logger.debug(
            "[listener] MESSAGE_UPDATE channel=%s message_id=%s", channel_id, message_id
        )
        msg_dict = {
            "id": message_id,
            "channel_id": channel_id,
            "author": data.get("author", {"username": "unknown"}),
            "timestamp": data.get("edited_timestamp") or data.get("timestamp", ""),
            "embeds": [
                {"title": e.get("title", ""), "description": e.get("description", "")}
                for e in data.get("embeds", [])
            ],
        }
        if "content" in data:
            msg_dict["content"] = data["content"]
        await handle_message_update(msg_dict, watched)

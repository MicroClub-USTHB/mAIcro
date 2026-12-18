import asyncio
import logging
from typing import Optional

import aiohttp

DISCORD_API = "https://discord.com/api/v10"
PAGE_SIZE = 100  # Discord's maximum page size for GET /channels/{id}/messages
MAX_RATE_LIMIT_RETRIES = 5

logger = logging.getLogger(__name__)


def snowflake_int(message_id) -> int:
    """Discord IDs are snowflakes: integers that grow with creation time."""
    return int(str(message_id))


class DiscordFetchError(RuntimeError):
    """Raised when a Discord channel fetch fails."""

    def __init__(self, channel_id: str, status_code: int | None, message: str):
        super().__init__(message)
        self.channel_id = channel_id
        self.status_code = status_code
        self.message = message


async def _get_json(
    session: aiohttp.ClientSession, url: str, headers: dict, channel_id: str
):
    """GET a Discord endpoint, waiting out 429 rate limits instead of failing.

    Returns the decoded JSON, or None for 404. Raises DiscordFetchError otherwise.
    """
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        async with session.get(url, headers=headers) as resp:
            if resp.status == 200:
                return await resp.json()
            if resp.status == 404:
                return None
            body = await resp.text()
            if resp.status == 429 and attempt < MAX_RATE_LIMIT_RETRIES:
                try:
                    retry_after = float(
                        (await resp.json(content_type=None))["retry_after"]
                    )
                except Exception:
                    retry_after = float(resp.headers.get("Retry-After", 1))
                logger.warning(
                    "[fetcher] rate limited on channel %s, retrying in %.2fs",
                    channel_id,
                    retry_after,
                )
                await asyncio.sleep(retry_after)
                continue
            raise DiscordFetchError(
                channel_id=channel_id,
                status_code=resp.status,
                message=f"Discord API error {resp.status} for channel {channel_id}: {body}",
            )
    raise AssertionError("unreachable")  # pragma: no cover


async def fetch_messages_page(
    bot_token: str,
    channel_id: str,
    after: str,
    limit: int = PAGE_SIZE,
) -> list[dict]:
    """Fetch the oldest `limit` messages whose ID is strictly greater than `after`.

    `after` can be any snowflake: the ID of a deleted message, or "0" for the start
    of the channel. Discord returns pages newest-first even with `after`, so the
    result is re-sorted oldest-first here; callers must not rely on Discord's order.
    """
    headers = {"Authorization": f"Bot {bot_token}"}
    url = f"{DISCORD_API}/channels/{channel_id}/messages?limit={limit}&after={after}"
    async with aiohttp.ClientSession() as session:
        batch = await _get_json(session, url, headers, channel_id)
    if batch is None:
        raise DiscordFetchError(
            channel_id=channel_id,
            status_code=404,
            message=f"Discord API error 404 for channel {channel_id}: unknown channel",
        )
    return sorted(batch, key=lambda m: snowflake_int(m["id"]))


async def fetch_channel_messages(
    bot_token: str,
    channel_id: str,
    limit: Optional[int] = None,
    after: Optional[str] = None,
    before: Optional[str] = None,
) -> list[dict]:
    """Fetch messages after or before a snowflake, following pagination.

    Pagination moves by the largest ID seen (after) or the smallest (before), so it
    does not depend on the order Discord returns a page in.
    """
    headers = {"Authorization": f"Bot {bot_token}"}
    all_messages: list[dict] = []

    async with aiohttp.ClientSession() as session:
        while limit is None or len(all_messages) < limit:
            batch_size = (
                PAGE_SIZE
                if limit is None
                else min(PAGE_SIZE, limit - len(all_messages))
            )
            url = f"{DISCORD_API}/channels/{channel_id}/messages?limit={batch_size}"
            if after:
                url += f"&after={after}"
            elif before:
                url += f"&before={before}"

            batch = await _get_json(session, url, headers, channel_id)
            if batch is None:
                raise DiscordFetchError(
                    channel_id=channel_id,
                    status_code=404,
                    message=f"Discord API error 404 for channel {channel_id}: unknown channel",
                )
            if not batch:
                break

            all_messages.extend(batch)
            ids = [snowflake_int(m["id"]) for m in batch]
            if after:
                after = str(max(ids))
            else:
                before = str(min(ids))

            if len(batch) < batch_size:
                break

    return all_messages


async def fetch_message_by_id(
    bot_token: str,
    channel_id: str,
    message_id: str,
) -> Optional[dict]:
    """Fetch a single message by its ID. Returns None if not found (deleted)."""
    headers = {"Authorization": f"Bot {bot_token}"}
    url = f"{DISCORD_API}/channels/{channel_id}/messages/{message_id}"

    async with aiohttp.ClientSession() as session:
        # None means 404: the message was deleted.
        return await _get_json(session, url, headers, channel_id)


async def fetch_all_channels(
    bot_token: str,
    channel_ids: list[str],
    limit_per_channel: Optional[int] = None,
    after: Optional[str] = None,
) -> dict[str, list[dict]]:
    results: dict[str, list[dict]] = {}
    for cid in channel_ids:
        results[cid] = await fetch_channel_messages(
            bot_token, cid, limit_per_channel, after=after
        )
    return results

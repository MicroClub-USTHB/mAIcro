"""
Ingestion pipeline — converts raw data into LangChain Documents
and pushes them into the Qdrant vector store.

Supports one source:
  1. Discord messages (from the discord_fetcher)

For startup audit (offline edit/delete reconciliation), see `core.audit`.

Ingestion cursor: the no-loss rule
----------------------------------
Each watched channel has a cursor C (a Discord snowflake, kept in Qdrant by
`core.state`). Discord snowflakes are integers that grow with creation time, and
`GET /messages?after=X` returns the oldest messages with ID > X for any X, even a
deleted message's ID or "0". The rule:

    INVARIANT: every message in the channel with ID <= C that has indexable text
    has a point in Qdrant (unless it was later deleted or edited to empty).

It holds because of how C is allowed to change:

1. Only `_sync_channel_locked` writes C, and only while holding the channel's lock,
   so no two writers race and nothing else can move C.
2. It fetches one page after C: all messages in (C, M], M being the page's newest
   ID. That page has no gaps, because Discord returns the oldest IDs after C.
3. It stores the page (`ingest_documents`) and moves C to M only after the store
   succeeds. If anything fails, C stays where it was and the next sync re-fetches
   the same page; duplicate checks make that retry safe.
4. C never needs to point at an existing message. Deleting the message at C leaves
   C alone: `after=C` still works, so deletes never move the cursor.
5. Live gateway events only *trigger* a sync (`request_sync`); they never write C,
   so a missed or failed event cannot open a gap behind the cursor.

Everything that would otherwise be lost is still above C and is picked up by the
next sync (the next message, a gateway reconnect, the startup catch-up, or
`POST /ingest/discord`). `core.audit` also backfills any message in its window
that is missing from Qdrant, to repair losses from before this rule existed.
"""

import asyncio
import logging
import uuid
import dataclasses

from langchain_core.documents import Document
from qdrant_client.http import models as qdrant_models
from qdrant_client.http.exceptions import UnexpectedResponse

from core.config import settings
from core.discord_fetcher import (
    PAGE_SIZE,
    DiscordFetchError,
    fetch_messages_page,
    snowflake_int,
)
from core.llm_provider import get_embeddings
from core.state import get_last_ingested_message_id, update_last_ingested_message_id
from core.vector_store import get_qdrant_client, get_vector_store

# Re-export run_startup_audit for backward compatibility
from core.audit import run_startup_audit

__all__ = ["ingest_documents", "ingest_from_discord", "run_startup_audit"]

logger = logging.getLogger(__name__)


def _is_missing_collection_error(message: str) -> bool:
    """Return True when an exception message indicates the Qdrant collection is missing."""
    if not message:
        return False
    lowered = message.lower()
    collection = settings.COLLECTION_NAME.lower()
    if collection not in lowered:
        return False
    return any(
        needle in lowered for needle in ("doesn't exist", "does not exist", "not found")
    )


def _is_missing_collection_exception(exc: Exception) -> bool:
    """Return True when an exception indicates the Qdrant collection is missing."""
    if isinstance(exc, UnexpectedResponse):
        if exc.status_code != 404:
            return False
        return _is_missing_collection_error(
            exc.content.decode("utf-8", errors="ignore")
        )
    return _is_missing_collection_error(str(exc))


def _bootstrap_collection() -> None:
    """Create the Qdrant collection (if missing) and clear vector-store cache."""
    client = get_qdrant_client()

    # Check if collection already exists
    if client.collection_exists(settings.COLLECTION_NAME):
        # Collection exists - just ensure indexes are created
        _ensure_collection_indexes(client)
        get_vector_store.cache_clear()
        return

    # Collection doesn't exist - need to get embedding size
    embedding = get_embeddings()
    vector_size = len(embedding.embed_query("collection bootstrap"))
    _ensure_collection_exists(vector_size)
    get_vector_store.cache_clear()


def _ensure_collection_indexes(client) -> None:
    """Ensure payload indexes exist on the collection.

    Qdrant Cloud requires explicit payload indexes for filtered queries.
    """
    # Ensure payload indexes exist (required by Qdrant Cloud for filtered queries)
    for field in ("metadata.channel_id", "metadata.message_id", "metadata.source"):
        try:
            client.create_payload_index(
                collection_name=settings.COLLECTION_NAME,
                field_name=field,
                field_schema=qdrant_models.PayloadSchemaType.KEYWORD,
            )
        except Exception:
            pass  # Index already exists or collection just created

    # Enable Full-Text Index on page_content for keyword/BM25 search (hybrid search)
    try:
        client.create_payload_index(
            collection_name=settings.COLLECTION_NAME,
            field_name="page_content",
            field_schema=qdrant_models.TextIndexParams(
                type=qdrant_models.TextIndexType.TEXT,
                tokenizer=qdrant_models.TokenizerType.WORD,
                min_token_len=2,
                max_token_len=None,
                lowercase=True,
            ),
        )
    except Exception as e:
        logger.warning(f"Full-text index creation for page_content: {e}")


def _docs_from_discord_messages(
    messages: list[dict],
    channel_id: str,
) -> list[Document]:
    """
    Convert raw Discord message dicts into LangChain Documents.
    Skips empty messages and bot commands.
    """
    docs: list[Document] = []
    for msg in messages:
        content = (msg.get("content") or "").strip()
        embed_lines = []
        for embed in msg.get("embeds") or []:
            if embed.get("title"):
                embed_lines.append(embed["title"])
            if embed.get("description"):
                embed_lines.append(embed["description"])
        # Embed-only messages (bot and webhook announcements) carry their text in
        # embeds; skipping them would drop that text for good once the cursor passes.
        if not content and not embed_lines:
            continue

        author = msg.get("author") or {}
        author_name = author.get("username", "unknown")
        timestamp = msg.get("timestamp", "")

        page_content = f"[{author_name}] {content}".rstrip()
        for line in embed_lines:
            page_content += f"\n{line}"

        metadata = {
            "source": "discord",
            "channel_id": channel_id,
            "message_id": msg.get("id", ""),
            "author": author_name,
            "timestamp": timestamp,
        }
        docs.append(Document(page_content=page_content, metadata=metadata))

    return docs


def _ensure_collection_exists(vector_size: int) -> None:
    """Create collection (if missing) and ensure payload indexes exist.

    Qdrant Cloud requires explicit payload indexes for filtered queries.
    Local Qdrant auto-indexes, so these calls are safe no-ops there.
    """
    client = get_qdrant_client()
    if not client.collection_exists(settings.COLLECTION_NAME):
        client.create_collection(
            collection_name=settings.COLLECTION_NAME,
            vectors_config=qdrant_models.VectorParams(
                size=vector_size,
                distance=qdrant_models.Distance.COSINE,
            ),
        )

    # Ensure payload indexes exist (required by Qdrant Cloud for filtered queries)
    for field in ("metadata.channel_id", "metadata.message_id", "metadata.source"):
        try:
            client.create_payload_index(
                collection_name=settings.COLLECTION_NAME,
                field_name=field,
                field_schema=qdrant_models.PayloadSchemaType.KEYWORD,
            )
        except Exception:
            pass  # Index already exists or collection just created

    # Enable Full-Text Index on page_content for keyword/BM25 search (hybrid search)
    try:
        client.create_payload_index(
            collection_name=settings.COLLECTION_NAME,
            field_name="page_content",
            field_schema=qdrant_models.TextIndexParams(
                type=qdrant_models.TextIndexType.TEXT,
                tokenizer=qdrant_models.TokenizerType.WORD,
                min_token_len=2,
                max_token_len=None,
                lowercase=True,
            ),
        )
    except Exception as e:
        logger.warning(f"Full-text index creation for page_content: {e}")


def ingest_documents(
    documents: list[Document],
    filter_duplicates: bool = True,
    ids: list[str] | None = None,
) -> int:
    """
    Push a list of LangChain Documents into the Qdrant vector store.
    Returns the number of documents ingested.

    Args:
        documents: List of LangChain Documents to ingest.
        filter_duplicates: If True, skip documents that already exist based on message_id.
        ids: Optional point IDs, one per document. Needs filter_duplicates=False,
            since filtering would misalign IDs and documents.
    """
    if not documents:
        return 0
    if ids is not None and (filter_duplicates or len(ids) != len(documents)):
        raise ValueError("ids needs filter_duplicates=False and one id per document")

    def _add(store) -> None:
        if ids is None:
            store.add_documents(documents)
        else:
            store.add_documents(documents, ids=ids)

    # Ensure collection exists with proper indexes before filtering/ingesting
    # This handles the case where collection was created by LangChain without indexes
    _bootstrap_collection()

    if filter_duplicates:
        documents, duplicate_count = _filter_duplicate_documents(documents)
        if not documents:
            logger.debug("[ingestion] All documents were duplicates, nothing to ingest")
            return 0

    try:
        _add(get_vector_store())
    except UnexpectedResponse as exc:
        if exc.status_code == 401:
            raise ValueError(
                "Qdrant unauthorized (401). Check QDRANT_URL and QDRANT_API_KEY in your .env."
            ) from exc
        if exc.status_code == 404 and _is_missing_collection_error(
            exc.content.decode("utf-8", errors="ignore")
        ):
            _bootstrap_collection()
            _add(get_vector_store())
        else:
            raise
    except Exception as exc:
        # First-run behavior: create the collection automatically if missing.
        if _is_missing_collection_error(str(exc)):
            _bootstrap_collection()
            _add(get_vector_store())
        else:
            raise
    return len(documents)


def _filter_by_message(channel_id: str, message_id: str) -> qdrant_models.Filter:
    """Build a Qdrant payload filter matching a specific (channel_id, message_id) pair."""
    return qdrant_models.Filter(
        must=[
            qdrant_models.FieldCondition(
                key="metadata.channel_id",
                match=qdrant_models.MatchValue(value=channel_id),
            ),
            qdrant_models.FieldCondition(
                key="metadata.message_id",
                match=qdrant_models.MatchValue(value=message_id),
            ),
        ]
    )


def _check_duplicate_message_ids(documents: list[Document]) -> set[str]:
    """
    Check which message IDs already exist in the vector store.
    Returns a set of message IDs that are already present.
    """
    client = get_qdrant_client()
    existing_ids: set[str] = set()

    channel_msg_ids: dict[str, list[str]] = {}
    for doc in documents:
        channel_id = doc.metadata.get("channel_id", "")
        message_id = doc.metadata.get("message_id", "")
        if channel_id and message_id:
            if channel_id not in channel_msg_ids:
                channel_msg_ids[channel_id] = []
            channel_msg_ids[channel_id].append(message_id)

    for channel_id, message_ids in channel_msg_ids.items():
        for msg_id in message_ids:
            try:
                count_result = client.count(
                    collection_name=settings.COLLECTION_NAME,
                    count_filter=_filter_by_message(channel_id, msg_id),
                    exact=True,
                )
            except Exception as exc:
                if _is_missing_collection_exception(exc):
                    return set()
                raise
            if count_result.count > 0:
                existing_ids.add(msg_id)

    return existing_ids


def _filter_duplicate_documents(
    documents: list[Document],
) -> tuple[list[Document], int]:
    """
    Filter out documents that already exist in the vector store based on message_id.
    Returns a tuple of (filtered_documents, duplicate_count).
    """
    if not documents:
        return documents, 0

    existing_ids = _check_duplicate_message_ids(documents)
    if not existing_ids:
        return documents, 0

    filtered = []
    duplicate_count = 0
    for doc in documents:
        msg_id = doc.metadata.get("message_id", "")
        if msg_id in existing_ids:
            duplicate_count += 1
            logger.debug("[ingestion] Skipping duplicate message_id=%s", msg_id)
        else:
            filtered.append(doc)

    if duplicate_count > 0:
        logger.info("[ingestion] Filtered %d duplicate message(s)", duplicate_count)

    return filtered, duplicate_count


def delete_message_from_store(channel_id: str, message_id: str) -> int:
    """
    Remove all Qdrant points whose payload matches (channel_id, message_id).
    Returns the number of points deleted (0 if none existed).
    """
    client = get_qdrant_client()
    try:
        count_result = client.count(
            collection_name=settings.COLLECTION_NAME,
            count_filter=_filter_by_message(channel_id, message_id),
            exact=True,
        )
    except Exception as exc:
        if _is_missing_collection_exception(exc):
            return 0
        raise
    n = count_result.count
    if n:
        client.delete(
            collection_name=settings.COLLECTION_NAME,
            points_selector=qdrant_models.FilterSelector(
                filter=_filter_by_message(channel_id, message_id)
            ),
        )
        logger.debug(
            "[ingestion] deleted %d point(s) for message_id=%s channel=%s",
            n,
            message_id,
            channel_id,
        )
    return n


MESSAGE_POINT_NAMESPACE = uuid.UUID("3f1c2b8e-7d4a-5e6f-9a0b-1c2d3e4f5a6b")


def message_point_id(channel_id: str, message_id: str) -> str:
    """Stable Qdrant point ID for a Discord message, so a re-write replaces it."""
    return str(
        uuid.uuid5(MESSAGE_POINT_NAMESPACE, f"discord:{channel_id}:{message_id}")
    )


def _delete_other_points(channel_id: str, message_id: str, keep_point_id: str) -> None:
    """Delete a message's points except `keep_point_id` (older copies of it)."""
    client = get_qdrant_client()
    selector = qdrant_models.Filter(
        must=_filter_by_message(channel_id, message_id).must,
        must_not=[qdrant_models.HasIdCondition(has_id=[keep_point_id])],
    )
    try:
        client.delete(
            collection_name=settings.COLLECTION_NAME,
            points_selector=qdrant_models.FilterSelector(filter=selector),
        )
    except Exception as exc:
        if not _is_missing_collection_exception(exc):
            raise


def update_message_in_store(message: dict, channel_id: str) -> int:
    """
    Replace a message's stored content with its current content.

    The new version is written before the old one is removed. If writing fails
    (embedding API or Qdrant down), the old version stays instead of the message
    disappearing. A message edited to have no text is deleted.
    """
    message_id = message.get("id", "")
    docs = _docs_from_discord_messages([message], channel_id)
    if not docs:
        delete_message_from_store(channel_id, message_id)
        return 0
    point_id = message_point_id(channel_id, message_id)
    count = ingest_documents(docs, filter_duplicates=False, ids=[point_id])
    _delete_other_points(channel_id, message_id, keep_point_id=point_id)
    return count


# ---------------------------------------------------------------------------
# Channel sync: the only code that moves the cursor (see module docstring)
# ---------------------------------------------------------------------------

# Waits between retries when a triggered sync fails; after the last one the sync
# gives up until the next trigger. The cursor has not moved, so nothing is lost.
SYNC_RETRY_DELAYS: tuple[float, ...] = (5, 15, 60, 300)


@dataclasses.dataclass
class _ChannelSync:
    lock: asyncio.Lock = dataclasses.field(default_factory=asyncio.Lock)
    pending: bool = False
    running: bool = False


_channel_syncs: dict[str, _ChannelSync] = {}


def _channel_sync(channel_id: str) -> _ChannelSync:
    if channel_id not in _channel_syncs:
        _channel_syncs[channel_id] = _ChannelSync()
    return _channel_syncs[channel_id]


def channel_lock(channel_id: str) -> asyncio.Lock:
    """Lock that serialises all writes for one channel (sync, edits, deletes)."""
    return _channel_sync(channel_id).lock


async def _sync_channel_locked(channel_id: str) -> int:
    """Ingest every message after the cursor, page by page. Caller holds the lock.

    Returns the number of documents written. Raises on any failure, leaving the
    cursor at the last page that was fully stored.
    """
    cursor = await asyncio.to_thread(get_last_ingested_message_id, channel_id)
    after = str(cursor) if cursor else "0"
    total = 0
    while True:
        page = await fetch_messages_page(
            bot_token=settings.DISCORD_BOT_TOKEN,
            channel_id=channel_id,
            after=after,
        )
        if not page:
            break
        if any(snowflake_int(m["id"]) <= snowflake_int(after) for m in page):
            raise RuntimeError(
                f"Discord returned messages at or before cursor {after} for channel "
                f"{channel_id}; refusing to move the cursor"
            )
        docs = _docs_from_discord_messages(page, channel_id)
        if docs:
            total += await asyncio.to_thread(ingest_documents, docs)
        newest = str(page[-1]["id"])
        await asyncio.to_thread(update_last_ingested_message_id, channel_id, newest)
        logger.debug("[sync] channel=%s cursor %s -> %s", channel_id, after, newest)
        after = newest
        if len(page) < PAGE_SIZE:
            break
    return total


async def sync_channel(channel_id: str) -> int:
    """Catch a channel up to the newest message, waiting for any running sync."""
    async with channel_lock(channel_id):
        return await _sync_channel_locked(channel_id)


async def request_sync(channel_id: str) -> None:
    """Ask for a sync of the channel without waiting for it (for live events).

    Requests that arrive during a sync are merged into one more pass, so a burst
    of messages costs about two syncs. Failures are retried with backoff.
    """
    state = _channel_sync(channel_id)
    state.pending = True
    if state.running:
        return
    state.running = True
    failures = 0
    try:
        while state.pending:
            state.pending = False
            try:
                async with state.lock:
                    count = await _sync_channel_locked(channel_id)
                failures = 0
                if count:
                    logger.info(
                        "[sync] ingested %d doc(s) from channel %s", count, channel_id
                    )
            except Exception as exc:
                if failures >= len(SYNC_RETRY_DELAYS):
                    logger.error(
                        "[sync] channel %s still failing after %d retries: %s. "
                        "Cursor unchanged; the next event or restart will retry.",
                        channel_id,
                        failures,
                        exc,
                    )
                    break
                delay = SYNC_RETRY_DELAYS[failures]
                failures += 1
                logger.warning(
                    "[sync] channel %s failed (%s), retrying in %ss",
                    channel_id,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
                state.pending = True
    finally:
        state.running = False


async def ingest_from_discord(limit_per_channel: int = 200) -> dict:
    """
    Catch every configured channel up from its cursor (or from the start).
    Returns a summary dict with per-channel counts.
    """
    if not settings.DISCORD_BOT_TOKEN:
        raise ValueError("DISCORD_BOT_TOKEN not set in environment.")
    if not settings.discord_channel_id_list:
        raise ValueError("DISCORD_CHANNEL_IDS not set in environment.")

    summary: dict[str, int] = {}
    errors: dict[str, str] = {}
    total = 0

    for channel_id in settings.discord_channel_id_list:
        try:
            count = await sync_channel(channel_id)
            summary[channel_id] = count
            total += count

        except DiscordFetchError as exc:
            if exc.status_code == 403:
                errors[channel_id] = (
                    "Missing access to channel. Ensure the bot is in the server and has "
                    "View Channel + Read Message History permissions."
                )
            elif exc.status_code == 401:
                errors[channel_id] = "Unauthorized bot token. Verify DISCORD_BOT_TOKEN."
            else:
                errors[channel_id] = exc.message
        except Exception as exc:
            errors[channel_id] = str(exc)

    return {
        "channels": summary,
        "errors": errors,
        "total_documents": total,
    }

import asyncio
from types import SimpleNamespace

from core import audit
from core import ingestion


def _message(message_id: str, content: str) -> dict:
    return {
        "id": message_id,
        "content": content,
        "author": {"username": "alice"},
        "timestamp": f"2026-03-10T08:0{message_id[-1]}:00+00:00",
        "embeds": [],
    }


def _point(message_id: str, channel_id: str, content: str):
    return SimpleNamespace(
        payload={
            "page_content": f"[alice] {content}",
            "metadata": {
                "channel_id": channel_id,
                "message_id": message_id,
                "source": "discord",
            },
        }
    )


def test_startup_audit_does_not_delete_messages_older_than_audited_window(monkeypatch):
    channel_id = "chan-1"
    deleted_ids: list[str] = []

    cursor_msg = _message("1005", "cursor")
    recent_messages = [
        _message("1004", "recent-1"),
        _message("1003", "recent-2"),
    ]
    qdrant_points = [
        _point("1002", channel_id, "older-outside-window"),
        _point("1003", channel_id, "recent-2"),
        _point("1004", channel_id, "recent-1"),
        _point("1005", channel_id, "cursor"),
    ]

    class FakeClient:
        def scroll(self, **kwargs):
            filter_obj = kwargs.get("scroll_filter")
            conditions = getattr(filter_obj, "must", []) if filter_obj else []
            message_ids = [
                getattr(getattr(cond, "match", None), "value", None)
                for cond in conditions
                if getattr(cond, "key", None) == "metadata.message_id"
            ]
            if message_ids == ["1005"]:
                return [_point("1005", channel_id, "cursor")], None
            return qdrant_points, None

        def count(self, **_kwargs):
            return SimpleNamespace(count=len(qdrant_points))

    async def fake_fetch_message_by_id(**_kwargs):
        return cursor_msg

    async def fake_fetch_channel_messages(**_kwargs):
        return recent_messages

    monkeypatch.setattr(
        audit, "get_last_ingested_message_id", lambda _channel_id: "1005"
    )
    monkeypatch.setattr(audit, "fetch_message_by_id", fake_fetch_message_by_id)
    monkeypatch.setattr(audit, "fetch_channel_messages", fake_fetch_channel_messages)
    monkeypatch.setattr(audit, "ensure_channel_in_state", lambda _channel_id: None)
    monkeypatch.setattr(ingestion, "_bootstrap_collection", lambda: None)
    monkeypatch.setattr(ingestion, "get_qdrant_client", lambda: FakeClient())
    monkeypatch.setattr(
        ingestion,
        "delete_message_from_store",
        lambda _channel_id, message_id: deleted_ids.append(message_id) or 1,
    )
    monkeypatch.setattr(
        ingestion, "update_message_in_store", lambda *_args, **_kwargs: 0
    )

    summary = asyncio.run(audit.run_startup_audit([channel_id], window=2))

    assert deleted_ids == []
    assert summary[channel_id]["deleted"] == 0
    assert summary[channel_id]["updated"] == 0


def test_startup_audit_deletes_missing_message_within_audited_window(monkeypatch):
    channel_id = "chan-1"
    deleted_ids: list[str] = []

    cursor_msg = _message("1005", "cursor")
    recent_messages = [
        _message("1003", "recent-2"),
        _message("1002", "recent-3"),
    ]
    qdrant_points = [
        _point("1002", channel_id, "recent-3"),
        _point("1003", channel_id, "recent-2"),
        _point("1004", channel_id, "deleted-offline"),
        _point("1005", channel_id, "cursor"),
    ]

    class FakeClient:
        def scroll(self, **kwargs):
            filter_obj = kwargs.get("scroll_filter")
            conditions = getattr(filter_obj, "must", []) if filter_obj else []
            message_ids = [
                getattr(getattr(cond, "match", None), "value", None)
                for cond in conditions
                if getattr(cond, "key", None) == "metadata.message_id"
            ]
            if message_ids == ["1005"]:
                return [_point("1005", channel_id, "cursor")], None
            return qdrant_points, None

        def count(self, **_kwargs):
            return SimpleNamespace(count=len(qdrant_points))

    async def fake_fetch_message_by_id(**_kwargs):
        return cursor_msg

    async def fake_fetch_channel_messages(**_kwargs):
        return recent_messages

    monkeypatch.setattr(
        audit, "get_last_ingested_message_id", lambda _channel_id: "1005"
    )
    monkeypatch.setattr(audit, "fetch_message_by_id", fake_fetch_message_by_id)
    monkeypatch.setattr(audit, "fetch_channel_messages", fake_fetch_channel_messages)
    monkeypatch.setattr(audit, "ensure_channel_in_state", lambda _channel_id: None)
    monkeypatch.setattr(ingestion, "_bootstrap_collection", lambda: None)
    monkeypatch.setattr(ingestion, "get_qdrant_client", lambda: FakeClient())
    monkeypatch.setattr(
        ingestion,
        "delete_message_from_store",
        lambda _channel_id, message_id: deleted_ids.append(message_id) or 1,
    )
    monkeypatch.setattr(
        ingestion, "update_message_in_store", lambda *_args, **_kwargs: 0
    )

    summary = asyncio.run(audit.run_startup_audit([channel_id], window=2))

    assert deleted_ids == ["1004"]
    assert summary[channel_id]["deleted"] == 1
    assert summary[channel_id]["updated"] == 0


def _patch_audit(
    monkeypatch, *, cursor, cursor_msg, recent, points, deleted, ingested, fetch_calls
):
    class FakeClient:
        def scroll(self, **kwargs):
            filter_obj = kwargs.get("scroll_filter")
            conditions = getattr(filter_obj, "must", []) if filter_obj else []
            ids = [
                getattr(getattr(c, "match", None), "value", None)
                for c in conditions
                if getattr(c, "key", None) == "metadata.message_id"
            ]
            if ids:
                return [
                    p for p in points if p.payload["metadata"]["message_id"] in ids
                ], None
            return points, None

        def count(self, **_kwargs):
            return SimpleNamespace(count=len(points))

    async def fake_fetch_message_by_id(**_kwargs):
        return cursor_msg

    async def fake_fetch_channel_messages(**kwargs):
        fetch_calls.append(kwargs)
        return recent

    monkeypatch.setattr(audit, "get_last_ingested_message_id", lambda _c: cursor)
    monkeypatch.setattr(audit, "fetch_message_by_id", fake_fetch_message_by_id)
    monkeypatch.setattr(audit, "fetch_channel_messages", fake_fetch_channel_messages)
    monkeypatch.setattr(audit, "ensure_channel_in_state", lambda _c: None)
    monkeypatch.setattr(ingestion, "_bootstrap_collection", lambda: None)
    monkeypatch.setattr(ingestion, "get_qdrant_client", lambda: FakeClient())
    monkeypatch.setattr(
        ingestion,
        "delete_message_from_store",
        lambda _c, mid: deleted.append(mid) or 1,
    )
    monkeypatch.setattr(ingestion, "update_message_in_store", lambda *_a, **_k: 0)
    monkeypatch.setattr(
        ingestion,
        "ingest_documents",
        lambda docs: (
            ingested.extend(d.metadata["message_id"] for d in docs) or len(docs)
        ),
    )


def test_startup_audit_keeps_cursor_when_cursor_message_was_deleted(monkeypatch):
    """Old code moved the cursor to the newest message, skipping all offline messages."""
    from core import state

    channel_id = "chan-1"
    deleted, ingested, fetch_calls = [], [], []
    cursor_writes = []
    monkeypatch.setattr(
        state, "update_last_ingested_message_id", lambda *a: cursor_writes.append(a)
    )
    _patch_audit(
        monkeypatch,
        cursor="1005",
        cursor_msg=None,  # deleted while offline
        recent=[_message("1004", "recent-1"), _message("1003", "recent-2")],
        points=[
            _point("1003", channel_id, "recent-2"),
            _point("1004", channel_id, "recent-1"),
            _point("1005", channel_id, "cursor"),
        ],
        deleted=deleted,
        ingested=ingested,
        fetch_calls=fetch_calls,
    )

    summary = asyncio.run(audit.run_startup_audit([channel_id], window=2))

    assert cursor_writes == []
    assert [c.get("before") for c in fetch_calls] == [
        "1005"
    ]  # no "newest message" fetch
    assert deleted == ["1005"]  # the deleted cursor message's point is removed
    assert summary[channel_id]["errors"] == []


def test_startup_audit_backfills_messages_missing_from_qdrant(monkeypatch):
    channel_id = "chan-1"
    deleted, ingested, fetch_calls = [], [], []
    _patch_audit(
        monkeypatch,
        cursor="1005",
        cursor_msg=_message("1005", "cursor"),
        recent=[
            _message("1004", "lost earlier"),
            _message("1003", "recent-2"),
            {**_message("1002", ""), "content": ""},  # no text: nothing to backfill
        ],
        points=[
            _point("1003", channel_id, "recent-2"),
            _point("1005", channel_id, "cursor"),
        ],
        deleted=deleted,
        ingested=ingested,
        fetch_calls=fetch_calls,
    )

    summary = asyncio.run(audit.run_startup_audit([channel_id], window=3))

    assert ingested == ["1004"]
    assert summary[channel_id]["backfilled"] == 1
    assert deleted == []

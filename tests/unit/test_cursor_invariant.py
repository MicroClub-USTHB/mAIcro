"""
Tests for the ingestion cursor's no-loss rule (see the `core.ingestion` docstring).

The targeted tests reproduce each way the cursor used to lose messages. The
randomized tests drive thousands of mixed event sequences (new messages, deletes
of the cursor message, edits, dropped gateway events, store failures part-way
through a page, restarts, concurrent events) and check the rule after every step.
"""

import asyncio

import pytest

from core import discord_listener, ingestion

from cursor_world import CHANNEL, WATCHED, World


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# The checker itself must catch a loss, or the randomized tests prove nothing
# ---------------------------------------------------------------------------


def test_invariant_checker_detects_a_cursor_jump_past_unstored_messages():
    world = World()
    world.ingest_now(world.post("stored"))
    world.post("never stored")
    newest = world.post("newest")
    world.cursor = newest["id"]  # what the old delete handler did

    with pytest.raises(AssertionError, match="missing from store"):
        world.check_invariant()


# ---------------------------------------------------------------------------
# Reviewer's case: deleting the cursor message with newer messages not ingested
# ---------------------------------------------------------------------------


def test_deleting_cursor_message_keeps_cursor_and_loses_nothing(monkeypatch):
    world = World().install(monkeypatch)
    cursor_msg = world.post("cursor message")
    world.ingest_now(cursor_msg)
    # Two messages arrive but their gateway events are lost (or not processed yet).
    pending = [world.post("unprocessed 1"), world.post("unprocessed 2")]

    del world.discord[int(cursor_msg["id"])]
    run(
        discord_listener.handle_message_delete(
            {"channel_id": CHANNEL, "id": cursor_msg["id"]}, WATCHED
        )
    )

    assert world.cursor == cursor_msg["id"], "delete must not move the cursor"
    assert cursor_msg["id"] not in world.store
    world.check_invariant()

    # Next sync starts after the deleted ID and finds both pending messages.
    newest = world.post("next live message")
    run(discord_listener.handle_message_create(newest, WATCHED))

    for msg in [*pending, newest]:
        assert msg["id"] in world.store
    assert world.cursor == newest["id"]


def test_deleting_cursor_message_then_restart_loses_nothing(monkeypatch):
    world = World().install(monkeypatch)
    cursor_msg = world.post("cursor")
    world.ingest_now(cursor_msg)
    offline = [world.post(f"offline {i}") for i in range(7)]  # more than one page
    del world.discord[int(cursor_msg["id"])]

    run(ingestion.ingest_from_discord())

    assert all(m["id"] in world.store for m in offline)
    assert world.cursor == offline[-1]["id"]


# ---------------------------------------------------------------------------
# Other ways the cursor used to skip messages
# ---------------------------------------------------------------------------


def test_failed_live_ingest_is_not_skipped_by_the_next_message(monkeypatch):
    """Old code: A fails, B succeeds and moves the cursor past A, so A is lost."""
    world = World().install(monkeypatch)
    world.ingest_now(world.post("start"))

    a = world.post("A")
    world.fail_rate = 1.0
    run(discord_listener.handle_message_create(a, WATCHED))  # gives up after retries
    assert a["id"] not in world.store
    world.check_invariant()

    world.fail_rate = 0.0
    b = world.post("B")
    run(discord_listener.handle_message_create(b, WATCHED))

    assert a["id"] in world.store and b["id"] in world.store
    assert world.cursor == b["id"]


def test_store_failing_part_way_through_a_page_keeps_cursor(monkeypatch):
    world = World().install(monkeypatch)
    msgs = [world.post(f"m{i}") for i in range(3)]
    calls = {"n": 0}
    real = world.ingest_documents

    def fail_on_second_doc(docs, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            world.store[docs[0].metadata["message_id"]] = docs[0].page_content
            raise RuntimeError("embedding API timeout")
        return real(docs, **kw)

    monkeypatch.setattr(ingestion, "ingest_documents", fail_on_second_doc)

    with pytest.raises(RuntimeError):
        run(ingestion.sync_channel(CHANNEL))
    assert world.cursor is None, "cursor must not move past a partly stored page"

    run(ingestion.sync_channel(CHANNEL))
    assert all(m["id"] in world.store for m in msgs)
    assert world.cursor == msgs[-1]["id"]


def test_cursor_write_failure_after_store_is_safe(monkeypatch):
    world = World().install(monkeypatch)
    msg = world.post("hello")

    def broken_set_cursor(channel_id, message_id):
        raise RuntimeError("qdrant upsert failed")

    monkeypatch.setattr(ingestion, "update_last_ingested_message_id", broken_set_cursor)
    with pytest.raises(RuntimeError):
        run(ingestion.sync_channel(CHANNEL))
    assert msg["id"] in world.store and world.cursor is None

    monkeypatch.setattr(ingestion, "update_last_ingested_message_id", world.set_cursor)
    run(ingestion.sync_channel(CHANNEL))
    assert world.cursor == msg["id"]


def test_dropped_gateway_events_are_recovered_by_the_next_sync(monkeypatch):
    world = World().install(monkeypatch)
    world.ingest_now(world.post("start"))
    missed = [world.post(f"while disconnected {i}") for i in range(5)]

    run(ingestion.request_sync(CHANNEL))  # what on_ready / on_resumed do

    assert all(m["id"] in world.store for m in missed)


def test_live_events_never_write_the_cursor(monkeypatch):
    world = World().install(monkeypatch)
    writes = []
    monkeypatch.setattr(
        ingestion,
        "update_last_ingested_message_id",
        lambda ch, mid: writes.append(("sync", mid)) or world.set_cursor(ch, mid),
    )
    msg = world.post("x")
    run(
        discord_listener.handle_message_delete(
            {"channel_id": CHANNEL, "id": "1"}, WATCHED
        )
    )
    run(discord_listener.handle_message_update({**msg, "content": "y"}, WATCHED))
    assert writes == []


def test_embed_only_messages_are_ingested(monkeypatch):
    world = World().install(monkeypatch)
    msg = world.post("", embeds=[{"title": "Hackathon", "description": "Sat 10am"}])
    run(ingestion.sync_channel(CHANNEL))
    assert world.store[msg["id"]] == "[alice]\nHackathon\nSat 10am"


def test_empty_messages_advance_the_cursor_without_a_point(monkeypatch):
    world = World().install(monkeypatch)
    msg = world.post("")  # image only, no text
    run(ingestion.sync_channel(CHANNEL))
    assert world.cursor == msg["id"] and msg["id"] not in world.store


def test_sync_refuses_messages_at_or_before_the_cursor(monkeypatch):
    world = World().install(monkeypatch)
    world.ingest_now(world.post("start"))
    old = world.post("old")

    async def bad_page(bot_token, channel_id, after, limit=None):
        return [{**old, "id": str(int(after) - 1)}]

    monkeypatch.setattr(ingestion, "fetch_messages_page", bad_page)
    before = world.cursor
    with pytest.raises(RuntimeError, match="refusing to move the cursor"):
        run(ingestion.sync_channel(CHANNEL))
    assert world.cursor == before


def test_partial_message_update_fetches_full_message(monkeypatch):
    """A MESSAGE_UPDATE without `content` must not wipe the stored text."""
    world = World().install(monkeypatch)
    msg = world.post("keep me")
    world.ingest_now(msg)

    run(
        discord_listener.handle_message_update(
            {"id": msg["id"], "channel_id": CHANNEL, "embeds": []}, WATCHED
        )
    )
    assert world.store[msg["id"]] == "[alice] keep me"


def test_bulk_delete_removes_every_message(monkeypatch):
    world = World().install(monkeypatch)
    msgs = [world.post(f"m{i}") for i in range(3)]
    for m in msgs:
        world.ingest_now(m)
    run(
        discord_listener.handle_bulk_message_delete(
            {"channel_id": CHANNEL, "ids": [m["id"] for m in msgs[:2]]}, WATCHED
        )
    )
    assert list(world.store) == [msgs[2]["id"]]


def test_requests_during_a_sync_are_merged_into_one_more_pass(monkeypatch):
    world = World().install(monkeypatch)
    world.yield_in_fetch = True
    passes = {"n": 0}
    real = ingestion._sync_channel_locked

    async def counting(channel_id):
        passes["n"] += 1
        return await real(channel_id)

    monkeypatch.setattr(ingestion, "_sync_channel_locked", counting)

    async def burst():
        msgs = [world.post(f"burst {i}") for i in range(10)]
        await asyncio.gather(*(ingestion.request_sync(CHANNEL) for _ in msgs))
        return msgs

    msgs = run(burst())
    assert passes["n"] == 2
    assert all(m["id"] in world.store for m in msgs)


# ---------------------------------------------------------------------------
# Randomized: the rule holds after every step of many mixed event sequences
# ---------------------------------------------------------------------------


async def _random_step(world: World, rng) -> None:
    r = rng.random()
    if r < 0.40:
        kind = rng.random()
        if kind < 0.15:
            msg = world.post("")
        elif kind < 0.25:
            msg = world.post("", embeds=[{"title": f"embed {rng.random():.3f}"}])
        else:
            msg = world.post(f"text {rng.random():.3f}")
        if rng.random() < 0.8:  # 20% of gateway events are lost
            await discord_listener.handle_message_create(msg, WATCHED)
    elif r < 0.55 and world.discord:
        # Favour deleting the cursor message: that is where the bug was.
        if world.cursor and int(world.cursor) in world.discord and rng.random() < 0.5:
            mid = int(world.cursor)
        else:
            mid = rng.choice(list(world.discord))
        del world.discord[mid]
        if rng.random() < 0.8:
            await discord_listener.handle_message_delete(
                {"channel_id": CHANNEL, "id": str(mid)}, WATCHED
            )
    elif r < 0.65 and world.discord:
        mid = rng.choice(list(world.discord))
        world.discord[mid]["content"] = rng.choice(["", f"edited {rng.random():.3f}"])
        payload = dict(world.discord[mid])
        if rng.random() < 0.3:
            payload.pop("content")  # partial update
        await discord_listener.handle_message_update(payload, WATCHED)
    elif r < 0.78:
        world.fail_rate = rng.choice([0.0, 0.0, 0.2, 0.5, 1.0])
    elif r < 0.88:
        await ingestion.ingest_from_discord()  # restart / manual ingest
    else:
        await ingestion.request_sync(CHANNEL)  # gateway reconnect


async def _scenario(world: World, rng, steps: int, concurrent: bool) -> None:
    for _ in range(steps):
        if concurrent:
            await asyncio.gather(
                *(_random_step(world, rng) for _ in range(rng.randint(1, 4)))
            )
        else:
            await _random_step(world, rng)
        world.check_invariant()

    world.fail_rate = 0.0
    await ingestion.ingest_from_discord()
    world.check_invariant()
    expected = world.expected()
    for mid, content in expected.items():
        assert world.store.get(mid) == content, f"message {mid} lost or stale"
    if world.discord:
        assert int(world.cursor) >= max(world.discord)


@pytest.mark.parametrize("seed", range(300))
def test_no_message_is_lost_in_random_sequences(monkeypatch, seed):
    world = World(seed=seed).install(monkeypatch)
    run(_scenario(world, world.rng, steps=60, concurrent=False))


@pytest.mark.parametrize("seed", range(150))
def test_no_message_is_lost_with_concurrent_events(monkeypatch, seed):
    world = World(seed=10_000 + seed).install(monkeypatch)
    world.yield_in_fetch = True
    run(_scenario(world, world.rng, steps=40, concurrent=True))

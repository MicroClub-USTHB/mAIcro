"""Tests for discord_fetcher: page order, pagination and rate limits."""

import asyncio

import pytest

from core import discord_fetcher


class FakeResponse:
    def __init__(self, status, body, headers=None):
        self.status = status
        self._body = body
        self.headers = headers or {}

    async def json(self, content_type="application/json"):
        return self._body

    async def text(self):
        return str(self._body)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def fake_session(responder, seen_urls):
    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def get(self, url, headers=None):
            seen_urls.append(url)
            return responder(url)

    return FakeSession


def _msgs(*ids):
    return [{"id": str(i)} for i in ids]


def test_page_is_sorted_oldest_first_even_though_discord_sends_newest_first(
    monkeypatch,
):
    urls = []
    monkeypatch.setattr(
        discord_fetcher.aiohttp,
        "ClientSession",
        fake_session(lambda url: FakeResponse(200, _msgs(105, 103, 101)), urls),
    )
    page = asyncio.run(discord_fetcher.fetch_messages_page("t", "c", after="100"))
    assert [m["id"] for m in page] == ["101", "103", "105"]
    assert "after=100" in urls[0]


def test_after_pagination_advances_by_newest_id(monkeypatch):
    """Discord pages are newest-first; following batch[-1] re-fetched the same page."""
    channel = list(range(1001, 1251))  # 250 messages after cursor 1000
    urls = []

    def responder(url):
        after = int(url.split("after=")[1])
        page = [i for i in channel if i > after][:100]
        return FakeResponse(200, _msgs(*reversed(page)))  # newest first, like Discord

    monkeypatch.setattr(
        discord_fetcher.aiohttp, "ClientSession", fake_session(responder, urls)
    )
    msgs = asyncio.run(discord_fetcher.fetch_channel_messages("t", "c", after="1000"))
    assert sorted(int(m["id"]) for m in msgs) == channel
    assert len(urls) == 3


def test_rate_limit_is_waited_out_not_raised(monkeypatch):
    responses = iter(
        [FakeResponse(429, {"retry_after": 0}), FakeResponse(200, _msgs(5))]
    )
    urls = []
    monkeypatch.setattr(
        discord_fetcher.aiohttp,
        "ClientSession",
        fake_session(lambda url: next(responses), urls),
    )
    page = asyncio.run(discord_fetcher.fetch_messages_page("t", "c", after="0"))
    assert [m["id"] for m in page] == ["5"] and len(urls) == 2


def test_other_errors_raise(monkeypatch):
    monkeypatch.setattr(
        discord_fetcher.aiohttp,
        "ClientSession",
        fake_session(lambda url: FakeResponse(403, "forbidden"), []),
    )
    with pytest.raises(discord_fetcher.DiscordFetchError) as exc:
        asyncio.run(discord_fetcher.fetch_messages_page("t", "c", after="0"))
    assert exc.value.status_code == 403

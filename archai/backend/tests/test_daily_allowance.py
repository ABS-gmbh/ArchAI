"""The daily allowance per visitor of a site open without a login (app/daily_allowance.py).

The gate is driven as ASGI with a small app behind it, so no route, model or
provider is involved: what is checked is who is counted, what a request
spends, what is given back, and what a visitor past the allowance is told.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from pydantic import ValidationError

import app.main as main
from app.config import Settings, settings
from app.daily_allowance import (
    COOKIE,
    COSTS,
    DailyAllowance,
    DailyAllowanceGate,
    network_of,
    refusal_detail,
    visitor_of,
)

QUESTION = "/api/chat/completions"
REGION = "/api/chat/label-analysis"
READ = "/api/ocr/extract_full_page"
DAY = 86_400
NOON = 20_000 * DAY + DAY // 2  # 12:00 UTC of some day


class Clock:
    def __init__(self, now: float = NOON) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class Site:
    """The gate in front of an app that answers *status* and counts what reached it."""

    def __init__(self, clock: Clock | None = None, *, max_keys: int = 1000) -> None:
        self.clock = clock or Clock()
        self.allowance = DailyAllowance(self.clock, max_keys=max_keys)
        self.reached = 0
        self.body_read = 0
        self.status = 200
        self.gate = DailyAllowanceGate(self._app, self.allowance)

    async def _app(self, scope: Any, receive: Any, send: Any) -> None:
        self.reached += 1
        message = await receive()
        self.body_read += len(message.get("body", b""))
        await send({"type": "http.response.start", "status": self.status, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": b"{}"})

    def call(
        self, path: str = QUESTION, *, method: str = "POST", cookie: str | None = None, address: str | None = "203.0.113.9"
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        status = 0
        headers: dict[str, str] = {}
        body = b""

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"x" * 64, "more_body": False}

        async def send(message: dict[str, Any]) -> None:
            nonlocal status, body
            if message["type"] == "http.response.start":
                status = message["status"]
                headers.update({name.decode(): value.decode() for name, value in message["headers"]})
            else:
                body += message.get("body", b"")

        scope = {
            "type": "http", "method": method, "path": path, "query_string": b"",
            "client": (address, 4000) if address else None,
            "headers": [(b"cookie", f"{COOKIE}={cookie}".encode())] if cookie else [],
        }
        asyncio.run(self.gate(scope, receive, send))
        return status, headers, json.loads(body or b"{}")


ANNA = "A" * 22
BEN = "B" * 22


@pytest.fixture(autouse=True)
def _allowance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "daily_allowance", 4)
    monkeypatch.setattr(settings, "daily_allowance_per_address", 0)
    monkeypatch.setattr(settings, "daily_allowance_contact", "contact@archive.example")
    monkeypatch.setattr(settings, "daily_allowance_cookie_secure", True)


def test_off_by_default_and_nothing_is_counted_or_set(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings(_env_file=None).daily_allowance == 0
    monkeypatch.setattr(settings, "daily_allowance", 0)
    site = Site()
    for _ in range(10):
        status, headers, _ = site.call()
        assert status == 200 and "set-cookie" not in headers
    assert site.reached == 10


def test_a_browser_spends_its_allowance_and_is_then_told_whom_to_write_to() -> None:
    site = Site()
    assert [site.call(cookie=ANNA)[0] for _ in range(2)] == [200, 200]  # two questions, 2 units each
    status, headers, body = site.call(cookie=ANNA)
    assert status == 429
    assert body["code"] == "daily_limit"
    assert body["contact"] == "contact@archive.example"
    assert body["detail"] == (
        "You have reached today's limit for this site. It starts again at 00:00 UTC. "
        "For further access, contact contact@archive.example."
    )
    # The workspace says the time a visitor can ask again from this (providerWait.ts).
    assert int(headers["retry-after"]) == body["resets_in_seconds"] == DAY // 2
    assert headers["cache-control"] == "no-store"
    assert site.reached == 2


def test_the_refusal_comes_before_any_of_the_body_is_read() -> None:
    site = Site()
    site.call(cookie=ANNA), site.call(cookie=ANNA)
    read_before = site.body_read
    assert site.call(READ, cookie=ANNA)[0] == 429
    assert site.body_read == read_before


def test_each_kind_of_request_spends_what_it_costs_the_provider() -> None:
    assert COSTS[("POST", QUESTION)] == 2
    assert COSTS[("POST", REGION)] == COSTS[("POST", READ)] == COSTS[("POST", "/api/ocr/page_with_trace")] == 1
    site = Site()
    assert site.call(QUESTION, cookie=ANNA)[0] == 200
    assert site.call(REGION, cookie=ANNA)[0] == 200
    assert site.call(READ, cookie=ANNA)[0] == 200
    assert site.allowance.spent(f"visitor:{ANNA}") == 4
    assert site.call(REGION, cookie=ANNA)[0] == 429
    # One unit left is not enough for a question, and still enough for a region.
    other = Site()
    for _ in range(3):
        other.call(READ, cookie=ANNA)
    assert other.call(QUESTION, cookie=ANNA)[0] == 429
    assert other.call(REGION, cookie=ANNA)[0] == 200


def test_what_only_fetches_or_detects_layout_spends_nothing() -> None:
    site = Site()
    for method, path in [
        ("GET", "/api/health"), ("GET", "/api/chat/models"), ("POST", "/api/predict/single"),
        ("POST", "/api/ocr/runs"), ("GET", "/api/ocr/trace/stream/abc"), ("GET", QUESTION),
    ]:
        for _ in range(6):
            assert site.call(path, method=method, cookie=ANNA)[0] == 200
    assert site.allowance.spent(f"visitor:{ANNA}") == 0


def test_another_browser_at_the_same_address_has_its_own_allowance() -> None:
    site = Site()
    site.call(cookie=ANNA), site.call(cookie=ANNA)
    assert site.call(cookie=ANNA)[0] == 429
    assert site.call(cookie=BEN)[0] == 200


def test_a_failed_request_gets_its_units_back() -> None:
    site = Site()
    for site.status in (422, 409, 429, 500, 502):
        assert site.call(cookie=ANNA)[0] == site.status
    assert site.allowance.spent(f"visitor:{ANNA}") == 0
    site.status = 200
    assert [site.call(cookie=ANNA)[0] for _ in range(3)] == [200, 200, 429]


def test_the_allowance_starts_again_at_midnight_utc() -> None:
    site = Site()
    site.call(cookie=ANNA), site.call(cookie=ANNA)
    assert site.call(cookie=ANNA)[0] == 429
    site.clock.now = NOON + DAY // 2 - 1
    status, headers, _ = site.call(cookie=ANNA)
    assert status == 429 and headers["retry-after"] == "1"
    site.clock.now = NOON + DAY // 2
    assert site.call(cookie=ANNA)[0] == 200


def test_a_refund_after_midnight_does_not_credit_the_new_day() -> None:
    allowance = DailyAllowance(clock := Clock())
    limits = {"visitor:x": 4}
    day, _ = allowance.spend(limits, 2)
    clock.now += DAY
    allowance.spend(limits, 2)
    allowance.refund(limits, 2, str(day))
    assert allowance.spent("visitor:x") == 2


def test_a_browser_without_the_cookie_is_given_one_that_ends_with_the_day() -> None:
    site = Site()
    status, headers, _ = site.call("/api/health", method="GET")
    assert status == 200
    cookie = headers["set-cookie"]
    name, _, value = cookie.split(";")[0].partition("=")
    assert name == COOKIE and visitor_of(f"{COOKIE}={value}") == value
    assert f"Max-Age={DAY // 2}" in cookie
    for attribute in ("Path=/api", "HttpOnly", "SameSite=Lax", "Secure"):
        assert attribute in cookie.split("; ")
    # A browser that has one is not given another.
    assert "set-cookie" not in site.call("/api/health", method="GET", cookie=value)[1]
    # Two browsers do not get the same id.
    assert site.call("/api/health", method="GET")[1]["set-cookie"] != cookie


def test_the_cookie_is_not_marked_secure_on_a_plain_http_site(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "daily_allowance_cookie_secure", False)
    assert "Secure" not in Site().call("/api/health", method="GET")[1]["set-cookie"]


def test_requests_without_a_cookie_share_one_allowance_per_address() -> None:
    """A script that sends no cookie, or a new one each time it is refused, has one browser's allowance."""
    site = Site()
    statuses = [site.call()[0] for _ in range(4)]
    assert statuses == [200, 200, 429, 429]
    # The refusal offers a cookie too; one of the wrong shape counts as none.
    assert "set-cookie" in site.call()[1]
    for forged in ("short", "A" * 23, "A" * 21 + "!", ""):
        assert site.call(cookie=forged or None)[0] == 429
    # Another address is not held back by it.
    assert site.call(address="198.51.100.7")[0] == 200


def test_the_ceiling_for_an_address_holds_whatever_cookies_are_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "daily_allowance_per_address", 6)
    site = Site()
    visitors = [f"{index:022d}" for index in range(10)]
    statuses = [site.call(cookie=visitor)[0] for visitor in visitors]
    assert statuses == [200, 200, 200] + [429] * 7
    status, _, body = site.call(cookie=visitors[9])
    assert status == 429
    assert body["detail"].startswith("Your network has reached today's limit for this site.")
    assert body["detail"].endswith("For further access, contact contact@archive.example.")
    # A browser refused by the ceiling has not spent anything of its own.
    assert site.allowance.spent(f"visitor:{visitors[9]}") == 0
    assert site.call(cookie=ANNA, address="198.51.100.7")[0] == 200


def test_an_ipv6_address_is_counted_as_its_64() -> None:
    assert network_of(("2001:db8:1:2:aaaa:bbbb:cccc:dddd", 1)) == network_of(("2001:db8:1:2::1", 1)) == "2001:db8:1:2::/64"
    assert network_of(("2001:db8:1:3::1", 1)) != network_of(("2001:db8:1:2::1", 1))
    assert network_of(("::ffff:203.0.113.9", 1)) == network_of(("203.0.113.9", 1)) == "203.0.113.9"
    assert network_of(None) == network_of(("not-an-address", 1)) == "unknown"


def test_without_a_contact_the_refusal_names_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "daily_allowance_contact", "")
    site = Site()
    site.call(cookie=ANNA), site.call(cookie=ANNA)
    _, _, body = site.call(cookie=ANNA)
    assert body["detail"] == "You have reached today's limit for this site. It starts again at 00:00 UTC."
    assert "contact" not in body
    assert refusal_detail("addr:x", "") == "Your network has reached today's limit for this site. It starts again at 00:00 UTC."


def test_a_full_table_refuses_new_visitors_and_keeps_the_known_ones() -> None:
    site = Site(max_keys=2)
    assert site.call(REGION, cookie=ANNA)[0] == 200
    assert site.call(REGION, cookie=BEN)[0] == 200
    assert site.call(REGION, cookie="C" * 22)[0] == 429
    assert site.call(REGION, cookie=ANNA)[0] == 200


def test_settings_refuse_a_negative_allowance_and_a_contact_of_several_lines() -> None:
    for name in ("daily_allowance", "daily_allowance_per_address"):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **{name: -1})
    with pytest.raises(ValidationError):
        Settings(_env_file=None, daily_allowance_contact="a@b.example\r\nSet-Cookie: x=1")
    assert Settings(_env_file=None, daily_allowance_contact="  a@b.example ").daily_allowance_contact == "a@b.example"


def test_the_app_refuses_past_the_allowance_inside_the_token_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """In the real app: no token, no count; with it, the allowance is applied before the route."""
    from fastapi.testclient import TestClient

    token = "token-for-tests-only-0123456789"
    monkeypatch.setattr(settings, "api_token", token)
    monkeypatch.setattr(settings, "daily_allowance", 1)
    client = TestClient(main.app)
    # Without the token nothing is counted and no cookie is handed out.
    refused = client.post(QUESTION, json={})
    assert refused.status_code == 401 and "set-cookie" not in refused.headers
    # With it, a question (2 units) is past an allowance of 1 at once.
    limited = client.post(QUESTION, json={}, headers={"X-API-Token": token})
    assert limited.status_code == 429
    assert limited.json()["code"] == "daily_limit"
    assert COOKIE in limited.headers["set-cookie"]
    # A request that spends nothing is answered as before, and health stays open.
    assert client.get("/api/health").status_code == 200

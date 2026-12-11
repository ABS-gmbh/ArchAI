"""A daily allowance per visitor, for a site open without a login (off unless DAILY_ALLOWANCE is set).

A public site has no accounts, and every question spends requests the
provider counts against one daily cap for the whole site: one visitor could
use it up for everyone. With DAILY_ALLOWANCE set, each browser may spend that
many units a day; past it a request is answered 429 with a sentence that says
so and, when DAILY_ALLOWANCE_CONTACT is set, whom to write to for more.

What a request spends (COSTS) follows what it costs the provider, measured on
the public site's own log on 2026-12-01 and 02 (11 questions, 8 picture
regions and 4 page reads made 34 provider requests): a question 2 (the answer
and its check), a picture region 1, a page read 1. A request that fails
(status 400 and above) gets its units back. Layout detection and everything a
browser only fetches spend nothing.

A browser is told apart by a cookie, because that is all a server has: a
network card's address (MAC) never leaves the visitor's own network, and
several people behind one router share one IP address. The cookie is a random
id with no meaning, HttpOnly, and it expires when the day's counts do (00:00
UTC), so it cannot follow anyone from one day to the next. Clearing it gives
a browser a new allowance. Two things bound that:

- A request without the cookie spends from one allowance shared by every
  such request from its address, so a script that sends none has one
  browser's allowance, not one per request.
- DAILY_ALLOWANCE_PER_ADDRESS, when set, is a ceiling for everything spent
  from one address (an IPv6 address counts as its /64), whatever cookies
  the requests carry. Set it to the per-browser allowance times the number
  of people expected behind one address (a seminar room, an office).

Counts are kept in process memory, like the login limit: one worker, one
count (docs/deployment.md), and a restart starts the day's counts again. No
address or id is written to disk or to the log.

The gate is ASGI middleware inside ApiTokenGate and outside the body limit: a
request past the allowance is refused before any of its body is received.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import math
import re
import secrets
import threading
import time
from collections.abc import Awaitable, Callable, Mapping, MutableMapping
from datetime import datetime, timedelta, timezone
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

COOKIE = "archai_visitor"
_VISITOR_ID = re.compile(r"[A-Za-z0-9_-]{22}")
_MAX_KEYS = 100_000

_QUESTION, _REGION, _READ = 2, 1, 1
# (method, path) -> units. A route that spends provider requests or reads a page.
COSTS: dict[tuple[str, str], int] = {
    ("POST", "/api/chat/completions"): _QUESTION,
    ("POST", "/api/chat/label-analysis"): _REGION,
    ("POST", "/api/ocr/extract_full_page"): _READ,
    ("POST", "/api/ocr/page_with_trace"): _READ,
    ("POST", "/api/ocr/extract"): _READ,
    ("POST", "/api/ocr/saia"): _READ,
    ("POST", "/api/agents/ocr"): _READ,
    ("POST", "/api/agents/ocr/extract"): _READ,
}


class DailyAllowance:
    """Units spent per key since 00:00 UTC, in memory."""

    def __init__(self, clock: Callable[[], float] = time.time, *, max_keys: int = _MAX_KEYS) -> None:
        self._clock = clock
        self._max_keys = max(1, int(max_keys))
        self._day = ""
        self._spent: dict[str, int] = {}
        self._lock = threading.Lock()

    def _now(self) -> datetime:
        return datetime.fromtimestamp(self._clock(), timezone.utc)

    def _roll(self) -> None:
        day = self._now().date().isoformat()
        if day != self._day:
            self._day = day
            self._spent.clear()

    def spend(self, limits: Mapping[str, int], cost: int) -> tuple[str | None, str | None]:
        """Spend *cost* from every key of *limits* (key -> its allowance), or from none.

        Returns (day, None) when it was spent, the day to hand to ``refund``;
        or (None, key) with the first key that has no room for it. A table
        that is full refuses a key it has not seen, so it stays bounded.
        """
        with self._lock:
            self._roll()
            for key, allowance in limits.items():
                if self._spent.get(key, 0) + cost > allowance:
                    return None, key
            new = [key for key in limits if key not in self._spent]
            if new and len(self._spent) + len(new) > self._max_keys:
                return None, new[0]
            for key in limits:
                self._spent[key] = self._spent.get(key, 0) + cost
            return self._day, None

    def refund(self, keys: Mapping[str, int], cost: int, day: str) -> None:
        """Give back what ``spend`` took on *day*; nothing if the day has passed."""
        with self._lock:
            self._roll()
            if day != self._day:
                return
            for key in keys:
                left = self._spent.get(key, 0) - cost
                if left > 0:
                    self._spent[key] = left
                else:
                    self._spent.pop(key, None)

    def spent(self, key: str) -> int:
        with self._lock:
            self._roll()
            return self._spent.get(key, 0)

    def seconds_to_reset(self) -> int:
        now = self._now()
        midnight = datetime(now.year, now.month, now.day, tzinfo=timezone.utc) + timedelta(days=1)
        # Rounded up: a wait that ends a moment early would be answered 429 again.
        return max(1, math.ceil((midnight - now).total_seconds()))


def network_of(client: Any) -> str:
    """The address a count is kept for: an IPv4 address, or an IPv6 address's /64."""
    host = client[0] if isinstance(client, (tuple, list)) and client else ""
    try:
        address = ipaddress.ip_address(str(host))
    except ValueError:
        return "unknown"
    if address.version == 6:
        mapped = address.ipv4_mapped
        if mapped is not None:
            return str(mapped)
        return str(ipaddress.ip_network(f"{address}/64", strict=False).network_address) + "/64"
    return str(address)


def visitor_of(cookie_header: str) -> str | None:
    """The visitor id in a Cookie header, or None when there is none of the right shape."""
    for pair in cookie_header.split(";"):
        name, equals, value = pair.strip().partition("=")
        if equals and name == COOKIE and _VISITOR_ID.fullmatch(value):
            return value
    return None


def refusal_detail(key: str, contact: str) -> str:
    who = "Your network has" if key.startswith("addr:") else "You have"
    detail = f"{who} reached today's limit for this site. It starts again at 00:00 UTC."
    return f"{detail} For further access, contact {contact}." if contact else detail


class DailyAllowanceGate:
    def __init__(self, app: ASGIApp, allowance: DailyAllowance | None = None) -> None:
        self.app = app
        self.allowance = allowance or DailyAllowance()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        per_browser = settings.daily_allowance
        if scope["type"] != "http" or per_browser <= 0 or not str(scope.get("path", "")).startswith("/api/"):
            await self.app(scope, receive, send)
            return
        headers = {name.decode("latin-1").lower(): value.decode("latin-1") for name, value in scope.get("headers") or []}
        visitor = visitor_of(headers.get("cookie", ""))
        cookie = None if visitor else self._new_cookie()
        cost = COSTS.get((str(scope.get("method", "")).upper(), scope["path"]), 0)
        if not cost:
            await self.app(scope, receive, _with_cookie(send, cookie))
            return

        address = network_of(scope.get("client"))
        limits = {f"visitor:{visitor}" if visitor else f"nocookie:{address}": per_browser}
        if settings.daily_allowance_per_address > 0:
            limits[f"addr:{address}"] = settings.daily_allowance_per_address
        day, full = self.allowance.spend(limits, cost)
        if day is None:
            logger.info("daily allowance: refused %s (%s)", scope["path"], str(full).partition(":")[0])
            await self._refuse(send, str(full), cookie)
            return

        allowance = self.allowance

        async def send_and_settle(message: Message) -> None:
            if message["type"] == "http.response.start" and int(message.get("status", 200)) >= 400:
                allowance.refund(limits, cost, day)
            await send(message)

        await self.app(scope, receive, _with_cookie(send_and_settle, cookie))

    def _new_cookie(self) -> bytes:
        # Gone when the day's counts are: the id is of no use after that.
        parts = [
            f"{COOKIE}={secrets.token_urlsafe(16)}",
            "Path=/api",
            f"Max-Age={self.allowance.seconds_to_reset()}",
            "HttpOnly",
            "SameSite=Lax",
        ]
        if settings.daily_allowance_cookie_secure:
            parts.append("Secure")
        return "; ".join(parts).encode("latin-1")

    async def _refuse(self, send: Send, key: str, cookie: bytes | None) -> None:
        contact = settings.daily_allowance_contact
        wait = self.allowance.seconds_to_reset()
        payload: dict[str, Any] = {"detail": refusal_detail(key, contact), "code": "daily_limit", "resets_in_seconds": wait}
        if contact:
            payload["contact"] = contact
        body = json.dumps(payload).encode()
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
            (b"retry-after", str(wait).encode()),
            (b"cache-control", b"no-store"),
        ]
        if cookie:
            headers.append((b"set-cookie", cookie))
        await send({"type": "http.response.start", "status": 429, "headers": headers})
        await send({"type": "http.response.body", "body": body})


def _with_cookie(send: Send, cookie: bytes | None) -> Send:
    if cookie is None:
        return send

    async def send_with_cookie(message: Message) -> None:
        if message["type"] == "http.response.start":
            message = {**message, "headers": [*(message.get("headers") or []), (b"set-cookie", cookie)]}
        await send(message)

    return send_with_cookie

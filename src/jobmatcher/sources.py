"""Collect job postings from public, documented job-board APIs.

Only official JSON endpoints are used (Greenhouse Job Board API, Lever Postings API,
Arbeitnow API). The client identifies itself, waits between requests to the same
host and stops on 401/403 instead of trying to get around them. Sites whose terms
forbid automated access (LinkedIn, Indeed, Glassdoor, ...) are intentionally not
supported.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from urllib.parse import urlparse

import requests

from .models import JobPosting
from .text import html_to_text

USER_AGENT = "ai-job-matcher/0.1 (+https://github.com/simonesquizzato/ai-job-matcher)"
MIN_DELAY_SECONDS = 2.0


class SourceError(RuntimeError):
    """Raised when a source refuses access or returns an unexpected payload."""


class PoliteSession:
    """HTTP session with a per-host delay, backoff on 429 and a hard stop on 401/403."""

    def __init__(self, min_delay: float = MIN_DELAY_SECONDS, timeout: float = 20.0):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.min_delay = min_delay
        self.timeout = timeout
        self._last_call: dict[str, float] = {}

    def get_json(self, url: str, params: dict | None = None, retries: int = 3):
        host = urlparse(url).netloc
        for attempt in range(retries):
            wait = self.min_delay - (time.monotonic() - self._last_call.get(host, 0.0))
            if wait > 0:
                time.sleep(wait)
            self._last_call[host] = time.monotonic()
            resp = self.session.get(url, params=params, timeout=self.timeout)
            if resp.status_code in (401, 403):
                raise SourceError(f"{host} refused access ({resp.status_code}); stopping.")
            if resp.status_code == 429:
                time.sleep(float(resp.headers.get("Retry-After", 10 * (attempt + 1))))
                continue
            resp.raise_for_status()
            return resp.json()
        raise SourceError(f"{host} kept rate-limiting the client; try again later.")


def _iso_from_ms(ms: int | None) -> str | None:
    if not ms:
        return None
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).date().isoformat()


def fetch_greenhouse(board: str, http: PoliteSession) -> list[JobPosting]:
    """Postings from a company's Greenhouse job board (``board`` is the board token)."""
    data = http.get_json(
        f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs", params={"content": "true"}
    )
    jobs = []
    for item in data.get("jobs", []):
        jobs.append(
            JobPosting(
                id=f"greenhouse:{board}:{item['id']}",
                title=item.get("title", ""),
                company=item.get("company_name") or board,
                description=html_to_text(item.get("content", "")),
                location=(item.get("location") or {}).get("name", ""),
                url=item.get("absolute_url", ""),
                source="greenhouse",
                published=(item.get("updated_at") or "")[:10] or None,
            )
        )
    return jobs


def fetch_lever(company: str, http: PoliteSession) -> list[JobPosting]:
    """Postings from a company's Lever job site (``company`` is the Lever slug)."""
    data = http.get_json(f"https://api.lever.co/v0/postings/{company}", params={"mode": "json"})
    if not isinstance(data, list):
        raise SourceError(f"Unexpected Lever payload for '{company}'.")
    jobs = []
    for item in data:
        parts = [item.get("descriptionPlain", "")]
        for section in item.get("lists", []):
            parts.append(section.get("text", ""))
            parts.append(html_to_text(section.get("content", "")))
        parts.append(item.get("additionalPlain", ""))
        jobs.append(
            JobPosting(
                id=f"lever:{company}:{item['id']}",
                title=item.get("text", ""),
                company=company,
                description="\n".join(p for p in parts if p),
                location=(item.get("categories") or {}).get("location", "") or "",
                url=item.get("hostedUrl", ""),
                source="lever",
                published=_iso_from_ms(item.get("createdAt")),
            )
        )
    return jobs


def fetch_arbeitnow(http: PoliteSession, pages: int = 1) -> list[JobPosting]:
    """Postings from the public Arbeitnow job-board API (mostly Europe and remote)."""
    jobs = []
    for page in range(1, pages + 1):
        data = http.get_json("https://www.arbeitnow.com/api/job-board-api", params={"page": page})
        for item in data.get("data", []):
            location = item.get("location", "")
            if item.get("remote"):
                location = f"{location} (remote)".strip()
            created = item.get("created_at")
            jobs.append(
                JobPosting(
                    id=f"arbeitnow:{item['slug']}",
                    title=item.get("title", ""),
                    company=item.get("company_name", ""),
                    description=html_to_text(item.get("description", "")),
                    location=location,
                    url=item.get("url", ""),
                    source="arbeitnow",
                    published=(
                        datetime.fromtimestamp(created, tz=timezone.utc).date().isoformat()
                        if created
                        else None
                    ),
                )
            )
        if not data.get("links", {}).get("next"):
            break
    return jobs

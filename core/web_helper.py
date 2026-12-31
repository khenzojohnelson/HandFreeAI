"""Direct URL builders for fast, reliable browser navigation (no scraping/OCR)."""

from __future__ import annotations

import re
from typing import Optional
from urllib.parse import quote_plus, urlencode, urlparse

_ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})
_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*):")

# YouTube search parameter that sorts results by upload date (latest first).
YOUTUBE_SORT_UPLOAD_DATE_SP = "CAI%3D"

_YOUTUBE_CMD_RE = re.compile(
    r"^(?:play|search|open|find|watch)\s+(?:on\s+youtube\s+)?(?P<query>.+?)(?:\s+on\s+youtube)?$",
    re.IGNORECASE,
)


def normalize_url(url: str) -> str:
    """Validate and normalize a URL to ``http://`` or ``https://``.

    Raises ``ValueError`` for empty URLs or unsafe schemes (e.g., ``javascript:``).
    """
    raw = (url or "").strip()
    if not raw:
        raise ValueError("URL cannot be empty.")

    scheme_match = _SCHEME_RE.match(raw)
    if scheme_match and "://" in raw:
        scheme = scheme_match.group(1).lower()
        if scheme not in _ALLOWED_SCHEMES:
            raise ValueError(f"Unsupported URL scheme: '{scheme}'.")
    elif scheme_match:
        remainder = raw[scheme_match.end() :]
        if re.match(r"^\d+(?:/|$|\?)", remainder):
            # Bare host:port (e.g., localhost:8000)
            raw = f"https://{raw}"
        else:
            raise ValueError(f"Unsupported URL scheme: '{scheme_match.group(1).lower()}'.")
    else:
        raw = f"https://{raw}"

    parsed = urlparse(raw)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        raise ValueError(f"Unsupported URL scheme: '{parsed.scheme}'.")
    if not parsed.netloc:
        raise ValueError(f"URL is missing a host: '{url}'.")
    return raw


def build_google_search_url(query: str) -> str:
    """Return a Google Search URL for the given query string."""
    cleaned = (query or "").strip()
    if not cleaned:
        return "https://www.google.com/"
    return f"https://www.google.com/search?{urlencode({'q': cleaned})}"


def build_youtube_search_url(query: str, latest: bool = False) -> str:
    """Return a YouTube search URL; when ``latest=True``, sort by upload date."""
    cleaned = (query or "").strip()
    if not cleaned:
        return "https://www.youtube.com/"
    encoded_q = quote_plus(cleaned)
    url = f"https://www.youtube.com/results?search_query={encoded_q}"
    if latest:
        url = f"{url}&sp={YOUTUBE_SORT_UPLOAD_DATE_SP}"
    return url


def build_youtube_watch_url(video_id: str) -> str:
    """Return a direct YouTube watch URL for a given video ID."""
    vid = (video_id or "").strip()
    if not vid:
        raise ValueError("YouTube video_id cannot be empty.")
    return f"https://www.youtube.com/watch?{urlencode({'v': vid})}"


def extract_youtube_query(text: str) -> Optional[tuple[str, bool]]:
    """Extract ``(query, latest)`` from simple voice phrases targeting YouTube.

    Returns ``None`` if the utterance does not explicitly mention YouTube.
    """
    raw = (text or "").strip()
    if "youtube" not in raw.lower():
        return None

    match = _YOUTUBE_CMD_RE.match(raw)
    if not match:
        return None

    query = match.group("query").strip()
    # Clean leftover "youtube" words if the regex captured them.
    query = re.sub(r"\b(?:on\s+)?youtube\b", "", query, flags=re.IGNORECASE).strip(" ,.")
    if not query:
        return None

    latest = bool(re.search(r"\b(?:latest|newest|recent|today|breaking)\b", query, re.IGNORECASE))
    return query, latest

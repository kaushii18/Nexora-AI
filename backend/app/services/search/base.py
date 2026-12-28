"""Abstract interface and immutable contracts for pluggable search providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import urlsplit

MAX_QUERY_LENGTH = 4_000
MAX_SEARCH_RESULTS = 50


# Domain validation helpers deliberately raise ValueError (not TypeError) for
# wrong types so callers can handle every invalid input uniformly.
# Ruff's TRY004 is suppressed for the same reason Pydantic uses ValueError.
def _clean_required_text(value: object, label: str) -> str:
    """Return a stripped string, rejecting non-strings, blanks and null bytes."""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string.")  # noqa: TRY004
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{label} must not be empty or whitespace.")
    if "\x00" in cleaned:
        raise ValueError(f"{label} must not contain null bytes.")
    return cleaned


def _clean_optional_text(value: object, label: str) -> str | None:
    """Return a stripped optional string, treating blanks as missing."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string.")  # noqa: TRY004
    cleaned = value.strip()
    if not cleaned:
        return None
    if "\x00" in cleaned:
        raise ValueError(f"{label} must not contain null bytes.")
    return cleaned


def _validate_url(value: object) -> str:
    """Return a stripped absolute http(s) URL, rejecting malformed values."""
    cleaned = _clean_required_text(value, "Search result URL")
    parts = urlsplit(cleaned)
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        raise ValueError("Search result URL must be an absolute http(s) URL.")
    return cleaned


def validate_query(query: object) -> str:
    """Validate a search query and return it stripped."""
    cleaned = _clean_required_text(query, "Search query")
    if len(cleaned) > MAX_QUERY_LENGTH:
        raise ValueError(f"Search query must not exceed {MAX_QUERY_LENGTH} characters.")
    return cleaned


def validate_max_results(max_results: object) -> int:
    """Validate a requested result count as a positive, non-boolean integer."""
    if isinstance(max_results, bool) or not isinstance(max_results, int):
        raise ValueError(  # noqa: TRY004
            "max_results must be a positive integer."
        )
    if not (1 <= max_results <= MAX_SEARCH_RESULTS):
        raise ValueError(f"max_results must be between 1 and {MAX_SEARCH_RESULTS}.")
    return max_results


@dataclass(frozen=True, slots=True)
class SearchResult:
    """A single normalized search result returned by a SearchProvider."""

    title: str
    url: str
    snippet: str
    source: str | None = None
    published_date: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "title", _clean_required_text(self.title, "Search result title")
        )
        object.__setattr__(self, "url", _validate_url(self.url))
        object.__setattr__(
            self, "snippet", _clean_required_text(self.snippet, "Search result snippet")
        )
        object.__setattr__(
            self,
            "source",
            _clean_optional_text(self.source, "Search result source"),
        )
        object.__setattr__(
            self,
            "published_date",
            _clean_optional_text(self.published_date, "Search result published date"),
        )


@dataclass(frozen=True, slots=True)
class SearchResponse:
    """Immutable collection of results returned by a single search call."""

    results: tuple[SearchResult, ...]
    provider: str

    def __post_init__(self) -> None:
        if isinstance(self.results, (str, bytes, bytearray)) or not isinstance(
            self.results, Iterable
        ):
            raise ValueError(  # noqa: TRY004
                "Search results must be an iterable of SearchResult."
            )
        items = tuple(self.results)
        for item in items:
            if not isinstance(item, SearchResult):
                raise ValueError(  # noqa: TRY004
                    "Search results must only contain SearchResult items."
                )
        object.__setattr__(self, "results", items)
        object.__setattr__(
            self,
            "provider",
            _clean_required_text(self.provider, "Search provider name"),
        )


class SearchProvider(ABC):
    """Base contract for pluggable web search providers.

    Implementations must be constructible without performing network I/O and
    must report whether they hold the configuration they need through
    :attr:`is_configured` before :meth:`search` is called.
    """

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Short lowercase identifier for this provider (e.g. 'none')."""

    @property
    @abstractmethod
    def is_configured(self) -> bool:
        """Whether the provider has all configuration required to run searches."""

    @abstractmethod
    async def search(self, query: str, max_results: int = 5) -> SearchResponse:
        """Run a web search for ``query`` and return at most ``max_results`` results.

        Implementations must reject blank queries and invalid ``max_results``
        using :func:`validate_query` and :func:`validate_max_results`.
        """

    @abstractmethod
    async def aclose(self) -> None:
        """Release any underlying async client resources.

        Implementations must tolerate repeated calls.
        """

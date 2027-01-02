"""Chat orchestration service connecting query classification, search, and AI generation."""

from __future__ import annotations

import ipaddress
import logging
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

from app.schemas.chat import ChatMessage
from app.services.ai import AIProvider, ChatResult
from app.services.ai.gemini import (
    GROUNDING_BLOCK_END,
    GROUNDING_BLOCK_START,
    GROUNDING_STATUS_END,
    GROUNDING_STATUS_START,
)
from app.services.search import SearchConfigurationError, SearchProvider, SearchResponse
from app.services.search.classifier import (
    ClassificationResult,
    QueryCategory,
    QueryClassifier,
    classify_query,
)

logger = logging.getLogger(__name__)

DEFAULT_SEARCH_MAX_RESULTS = 5
MAX_GROUNDING_RESULTS = 5
MAX_GROUNDING_EXCERPT_CHARS = 1_000
MAX_GROUNDING_CONTEXT_CHARS = 6_000
MAX_PUBLISHED_DATE_CHARS = 64

NO_USABLE_RESULTS_CONTEXT = (
    f"{GROUNDING_STATUS_START}\n"
    "No usable search results were found for this query.\n"
    f"{GROUNDING_STATUS_END}"
)

_DISABLED_SEARCH_PROVIDERS = frozenset({"none", "disabled"})
_BIDI_AND_BOM_CHARS = frozenset(
    {
        "\u200e",
        "\u200f",
        "\u202a",
        "\u202b",
        "\u202c",
        "\u202d",
        "\u202e",
        "\u2066",
        "\u2067",
        "\u2068",
        "\u2069",
        "\ufeff",
    }
)
_WHITESPACE_RUN_RE = re.compile(r"\s+")
_SOURCE_ID_RE = re.compile(r"\[S(\d+)\]", re.IGNORECASE)
_DELIMITER_TAG_RE = re.compile(
    r"</?(?:untrusted_search_results|end_untrusted_search_results|"
    r"search_status|end_search_status|system|developer|assistant|user|"
    r"instructions)\b[^>]*>",
    re.IGNORECASE,
)
_HOSTNAME_LABEL_RE = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-]\d{2}:\d{2})?$",
    re.IGNORECASE,
)
_RFC2822_SAFE_RE = re.compile(r"^[A-Za-z0-9, :+\-]+$")


@dataclass(frozen=True, slots=True)
class GroundingSource:
    """A validated source included in the AI grounding context."""

    id: str
    title: str
    url: str
    published_date: str | None = None


@dataclass(frozen=True, slots=True)
class ChatOrchestrationResult:
    """Internal result retaining AI output, classification, and optional search data."""

    chat_result: ChatResult
    classification: ClassificationResult
    search_response: SearchResponse | None = None
    sources: tuple[GroundingSource, ...] = ()


def _is_forbidden_control_char(char: str) -> bool:
    return unicodedata.category(char) == "Cc" or char in _BIDI_AND_BOM_CHARS


def _sanitize_grounding_text(
    value: object,
    *,
    max_length: int | None = None,
) -> str | None:
    """Normalize control chars, neutralize delimiters/fake IDs, and enforce length."""
    if not isinstance(value, str):
        return None
    normalized_chars = [
        " " if ch in ("\r", "\n", "\t") else ch
        for ch in value
        if ch in ("\r", "\n", "\t") or not _is_forbidden_control_char(ch)
    ]
    cleaned = "".join(normalized_chars)
    cleaned = cleaned.replace("<<<", "< < <").replace(">>>", "> > >")
    cleaned = _DELIMITER_TAG_RE.sub(lambda m: f"({m.group(0)[1:-1]})", cleaned)
    cleaned = _SOURCE_ID_RE.sub(r"(S\1)", cleaned)
    cleaned = _WHITESPACE_RUN_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return None
    if max_length is not None and len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip()
        if not cleaned:
            return None
    return cleaned


def _validate_grounding_url(value: object) -> str | None:
    """Validate an absolute http(s) URL without credentials or malformed hostnames."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if any(
        _is_forbidden_control_char(ch)
        or ch.isspace()
        or ch in ("\\", "<", ">", '"', "'", "`")
        for ch in cleaned
    ):
        return None

    try:
        parts = urlsplit(cleaned)
        if parts.scheme.lower() not in ("http", "https"):
            return None
        if not parts.netloc or "@" in parts.netloc:
            return None
        if parts.username is not None or parts.password is not None:
            return None
        if parts.netloc.endswith(":"):
            return None
        port = parts.port
        hostname = parts.hostname
    except ValueError:
        return None

    if port is not None and port == 0:
        return None
    if not hostname or "%" in hostname:
        return None

    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        try:
            ascii_host = hostname.encode("idna").decode("ascii")
        except UnicodeError:
            return None
        if (
            not ascii_host
            or len(ascii_host) > 253
            or ascii_host.startswith(".")
            or ascii_host.endswith(".")
            or "." not in ascii_host
        ):
            return None
        labels = ascii_host.split(".")
        if labels[-1].isdigit():
            return None
        if not all(_HOSTNAME_LABEL_RE.match(label) for label in labels):
            return None

    return cleaned


def _validate_published_date(value: object) -> str | None:
    """Accept only valid ISO 8601 or RFC 2822 published date strings."""
    if not isinstance(value, str):
        return None
    if any(
        _is_forbidden_control_char(ch) or ch in ("\r", "\n", "\t", "<", ">", "[", "]")
        for ch in value
    ):
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > MAX_PUBLISHED_DATE_CHARS:
        return None

    if _ISO_DATE_RE.match(cleaned):
        try:
            date.fromisoformat(cleaned)
        except ValueError:
            return None
        return cleaned

    if _ISO_DATETIME_RE.match(cleaned):
        iso_candidate = (
            f"{cleaned[:-1]}+00:00" if cleaned.endswith(("Z", "z")) else cleaned
        )
        try:
            datetime.fromisoformat(iso_candidate)
        except ValueError:
            return None
        return cleaned

    if _RFC2822_SAFE_RE.match(cleaned):
        try:
            parsed = parsedate_to_datetime(cleaned)
        except (TypeError, ValueError, IndexError):
            return None
        if isinstance(parsed, datetime):
            return cleaned

    return None


def _wrap_grounding_entries(entries: Sequence[str]) -> str:
    return (
        f"{GROUNDING_BLOCK_START}\n" + "\n\n".join(entries) + f"\n{GROUNDING_BLOCK_END}"
    )


def _build_grounding_context(
    search_response: SearchResponse | None,
    *,
    max_results: int = MAX_GROUNDING_RESULTS,
    max_excerpt_chars: int = MAX_GROUNDING_EXCERPT_CHARS,
    max_context_chars: int = MAX_GROUNDING_CONTEXT_CHARS,
) -> tuple[str | None, tuple[GroundingSource, ...]]:
    """Format validated search results into a bounded grounding context string.

    Character limits are strict character caps (not token limits) covering source
    IDs, titles, URLs, optional published dates, excerpts, formatting, and
    delimiters. Returns ``None`` when no usable results fit.
    """
    if search_response is None:
        return None, ()
    effective_max_results = min(max_results, MAX_GROUNDING_RESULTS)
    effective_max_excerpt = min(max_excerpt_chars, MAX_GROUNDING_EXCERPT_CHARS)
    effective_max_context = min(max_context_chars, MAX_GROUNDING_CONTEXT_CHARS)
    if effective_max_results <= 0 or effective_max_excerpt <= 0:
        return None, ()

    entries: list[str] = []
    sources: list[GroundingSource] = []
    for result in search_response.results:
        if len(entries) >= effective_max_results:
            break

        title = _sanitize_grounding_text(result.title)
        url = _validate_grounding_url(result.url)
        excerpt = _sanitize_grounding_text(
            result.snippet,
            max_length=effective_max_excerpt,
        )
        if title is None or url is None or excerpt is None:
            continue

        published_date = _validate_published_date(result.published_date)
        source_label = f"S{len(entries) + 1}"
        source_id = f"[{source_label}]"
        lines = [
            source_id,
            f"Title: {title}",
            f"URL: {url}",
        ]
        if published_date is not None:
            lines.append(f"Published: {published_date}")
        lines.append(f"Excerpt: {excerpt}")
        entry = "\n".join(lines)

        candidate_text = _wrap_grounding_entries([*entries, entry])
        if len(candidate_text) > effective_max_context:
            continue
        entries.append(entry)
        sources.append(
            GroundingSource(
                id=source_label,
                title=title,
                url=url,
                published_date=published_date,
            )
        )

    if not entries:
        return None, ()
    return _wrap_grounding_entries(entries), tuple(sources)


def format_grounding_context(
    search_response: SearchResponse | None,
    *,
    max_results: int = MAX_GROUNDING_RESULTS,
    max_excerpt_chars: int = MAX_GROUNDING_EXCERPT_CHARS,
    max_context_chars: int = MAX_GROUNDING_CONTEXT_CHARS,
) -> str | None:
    context, _sources = _build_grounding_context(
        search_response,
        max_results=max_results,
        max_excerpt_chars=max_excerpt_chars,
        max_context_chars=max_context_chars,
    )
    return context

def _validate_classification(result: object) -> ClassificationResult:
    """Ensure a classifier produced a valid, internally consistent result."""
    if not isinstance(result, ClassificationResult):
        raise TypeError("Query classifier returned an invalid classification result.")
    if result.needs_search and result.category is QueryCategory.DIRECT:
        raise ValueError(
            "Query classifier returned an inconsistent classification: "
            "needs_search=True with category=direct."
        )
    if not result.needs_search and result.category is not QueryCategory.DIRECT:
        raise ValueError(
            "Query classifier returned an inconsistent classification: "
            f"needs_search=False with category={result.category.value}."
        )
    return result


async def process_chat_message(
    *,
    message: str,
    history: Sequence[ChatMessage] = (),
    ai_provider: AIProvider,
    search_provider: SearchProvider,
    classifier: QueryClassifier | None = None,
    search_max_results: int = DEFAULT_SEARCH_MAX_RESULTS,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
) -> ChatOrchestrationResult:
    """Classify a user message, run search when required, and generate an AI reply.

    Direct queries bypass search and pass ``grounding_context=None``.
    Search-required queries fail explicitly when search is disabled or fails,
    format usable results within strict character limits, and clearly distinguish
    empty/unusable search outcomes from grounded responses.
    """
    cleaned_message = message.strip()
    raw_classification = (
        classifier.classify(cleaned_message)
        if classifier is not None
        else classify_query(cleaned_message)
    )
    classification = _validate_classification(raw_classification)

    should_search = (
        classification.needs_search
        and classification.category is not QueryCategory.DIRECT
    )

    search_response: SearchResponse | None = None
    search_executed = False
    grounding_context: str | None = None
    grounding_sources: tuple[GroundingSource, ...] = ()
    grounding_mode = "none"

    if should_search:
        normalized_provider = search_provider.provider_name.strip().lower()
        if normalized_provider in _DISABLED_SEARCH_PROVIDERS:
            raise SearchConfigurationError(
                "Web search is disabled (SEARCH_PROVIDER is set to 'none'), "
                "but this query requires web search."
            )
        search_response = await search_provider.search(
            cleaned_message,
            max_results=search_max_results,
        )
        search_executed = True
        formatted, grounding_sources = _build_grounding_context(search_response)
        if formatted is not None:
            grounding_context = formatted
            grounding_mode = "grounded"
        else:
            grounding_context = NO_USABLE_RESULTS_CONTEXT
            grounding_mode = "no_usable_results"

    logger.debug(
        "Chat routing decision (category=%s, needs_search=%s, search_executed=%s, "
        "search_provider=%s, result_count=%d, grounding_mode=%s, grounding_chars=%d)",
        classification.category.value,
        classification.needs_search,
        search_executed,
        search_provider.provider_name,
        len(search_response.results) if search_response is not None else 0,
        grounding_mode,
        len(grounding_context) if grounding_context is not None else 0,
    )

    chat_result = await ai_provider.generate_chat_response(
        message=cleaned_message,
        history=history,
        system_prompt=system_prompt,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        grounding_context=grounding_context,
    )

    return ChatOrchestrationResult(
        chat_result=chat_result,
        classification=classification,
        search_response=search_response,
        sources=grounding_sources,
    )

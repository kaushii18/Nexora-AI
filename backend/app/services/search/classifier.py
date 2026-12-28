"""Deterministic query classifier for routing requests to direct chat or web search."""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from app.services.search.base import MAX_QUERY_LENGTH

_WHITESPACE_RE = re.compile(r"\s+")
_PURE_MATH_RE = re.compile(r"^[\d\s+\-*/().%^=]+$")
_APOSTROPHE_TRANSLATION = str.maketrans({"\u2019": "'", "\u2018": "'"})


class QueryCategory(StrEnum):
    """High-level routing categories returned by a QueryClassifier."""

    DIRECT = "direct"
    CURRENT_INFO = "current_info"
    NEWS = "news"
    RESEARCH = "research"
    SOURCES = "sources"


_SEARCH_CATEGORY_PRIORITY: dict[QueryCategory, int] = {
    QueryCategory.SOURCES: 4,
    QueryCategory.NEWS: 3,
    QueryCategory.RESEARCH: 2,
    QueryCategory.CURRENT_INFO: 1,
}


def _validate_confidence(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("confidence must be a finite number between 0.0 and 1.0.")  # noqa: TRY004
    as_float = float(value)
    if not math.isfinite(as_float) or not (0.0 <= as_float <= 1.0):
        raise ValueError("confidence must be a finite number between 0.0 and 1.0.")
    return as_float


def _validate_rule_names(values: object) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Iterable):
        raise ValueError("matched_rules must be an iterable of rule name strings.")  # noqa: TRY004
    items: list[str] = []
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Each matched rule name must be a non-empty string.")
        items.append(item.strip())
    return tuple(items)


@dataclass(frozen=True, slots=True)
class ClassificationResult:
    """Structured outcome produced by a QueryClassifier."""

    needs_search: bool
    category: QueryCategory
    requires_sources: bool = False
    confidence: float = 0.0
    reason: str = ""
    matched_rules: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.needs_search, bool):
            raise ValueError("needs_search must be a boolean.")  # noqa: TRY004
        if not isinstance(self.category, QueryCategory):
            raise ValueError("category must be a QueryCategory member.")  # noqa: TRY004
        if not isinstance(self.requires_sources, bool):
            raise ValueError("requires_sources must be a boolean.")  # noqa: TRY004
        if not isinstance(self.reason, str):
            raise ValueError("reason must be a string.")  # noqa: TRY004
        object.__setattr__(self, "confidence", _validate_confidence(self.confidence))
        object.__setattr__(self, "reason", self.reason.strip())
        object.__setattr__(
            self,
            "matched_rules",
            _validate_rule_names(self.matched_rules),
        )


@dataclass(frozen=True, slots=True)
class ClassificationRule:
    """A single declarative regex rule contributing to query classification."""

    name: str
    category: QueryCategory
    pattern: re.Pattern[str]
    weight: float = 0.7
    requires_sources: bool = False
    override_direct_intent: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Rule name must be a non-empty string.")
        if not isinstance(self.category, QueryCategory):
            raise ValueError("Rule category must be a QueryCategory member.")  # noqa: TRY004
        if not isinstance(self.pattern, re.Pattern):
            raise ValueError("Rule pattern must be a compiled regular expression.")  # noqa: TRY004
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "weight", _validate_confidence(self.weight))


class QueryClassifier(ABC):
    """Base contract for deterministic or pluggable query classifiers."""

    @property
    @abstractmethod
    def classifier_name(self) -> str:
        """Short lowercase identifier for this classifier."""

    @abstractmethod
    def classify(self, query: object) -> ClassificationResult:
        """Classify ``query`` without performing network or LLM calls."""


def _compile(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


DEFAULT_SEARCH_RULES: tuple[ClassificationRule, ...] = (
    # Explicit source / citation / verification requests
    ClassificationRule(
        name="explicit_sources_request",
        category=QueryCategory.SOURCES,
        pattern=_compile(
            r"\b(?:give|provide|share|show|list|include|find|need|want|get)\s+"
            r"(?:me\s+)?(?:some\s+|the\s+|a\s+few\s+)?"
            r"(?:reliable\s+|credible\s+|official\s+|verified\s+|external\s+|authoritative\s+)?"
            r"(?:sources?|citations?|references?|reference\s+links?|links?|urls?)\b"
        ),
        weight=0.95,
        requires_sources=True,
        override_direct_intent=True,
    ),
    ClassificationRule(
        name="with_sources_modifier",
        category=QueryCategory.SOURCES,
        pattern=_compile(
            r"\b(?:with|citing|cite)\s+(?:your\s+|some\s+|the\s+|external\s+|reliable\s+|credible\s+|official\s+)?"
            r"(?:sources?|citations?|references?|links?)\b"
        ),
        weight=0.9,
        requires_sources=True,
        override_direct_intent=True,
    ),
    ClassificationRule(
        name="source_verification_request",
        category=QueryCategory.SOURCES,
        pattern=_compile(
            r"\b(?:source\s+links?|fact[- ]check\b|"
            r"where\s+(?:can\s+i|do\s+i|to)\s+(?:verify|read\s+more|check\s+the\s+source))\b"
        ),
        weight=0.9,
        requires_sources=True,
        override_direct_intent=True,
    ),
    # Explicit web search commands
    ClassificationRule(
        name="explicit_web_search",
        category=QueryCategory.CURRENT_INFO,
        pattern=_compile(
            r"\b(?:search\s+(?:the\s+)?web|web\s+search|browse\s+(?:the\s+)?web|"
            r"look\s+(?:this|it|that)\s+up\s+online|find\s+online|check\s+online|"
            r"search\s+online|google\s+(?:this|it|for))\b"
        ),
        weight=0.95,
        override_direct_intent=True,
    ),
    # News and latest developments
    ClassificationRule(
        name="breaking_or_latest_news",
        category=QueryCategory.NEWS,
        pattern=_compile(
            r"\b(?:breaking\s+news|"
            r"latest\s+(?:\w+\s+){0,2}"
            r"(?:news|updates?|developments?|headlines?|announcements?|reports?|trends?|events?|stories))\b"
        ),
        weight=0.9,
    ),
    ClassificationRule(
        name="temporal_news_digest",
        category=QueryCategory.NEWS,
        pattern=_compile(
            r"\b(?:today'?s|yesterday'?s|this\s+(?:week'?s|month'?s))\s+(?:\w+\s+){0,3}"
            r"(?:news|headlines?|updates?|developments?|events?)\b"
        ),
        weight=0.92,
    ),
    ClassificationRule(
        name="recent_events_or_news",
        category=QueryCategory.NEWS,
        pattern=_compile(
            r"\b(?:recent|current)\s+(?:\w+\s+){0,2}"
            r"(?:news|developments?|events?|headlines?|updates?|announcements?|trends?|controversies)\b"
        ),
        weight=0.85,
    ),
    ClassificationRule(
        name="news_about_or_what_happened",
        category=QueryCategory.NEWS,
        pattern=_compile(
            r"\b(?:news\s+(?:about|on|for|today|from)|"
            r"what\s+happened\s+(?:in\s+\w+\s+)?(?:today|yesterday|recently|this\s+week|last\s+night))\b"
        ),
        weight=0.85,
    ),
    ClassificationRule(
        name="top_headlines",
        category=QueryCategory.NEWS,
        pattern=_compile(r"\b(?:top|major|daily)\s+(?:news|headlines?)\b"),
        weight=0.85,
    ),
    # Research papers, studies, and recent publications
    ClassificationRule(
        name="recent_research_papers",
        category=QueryCategory.RESEARCH,
        pattern=_compile(
            r"\b(?:recent|latest|new|newest|202[5-9]|203\d)\s+(?:\w+\s+){0,2}"
            r"(?:research\s+papers?|academic\s+papers?|papers?|studies|preprints?|arxiv\s+papers?|"
            r"publications?|whitepapers?|findings?|benchmarks?)\b"
        ),
        weight=0.9,
    ),
    ClassificationRule(
        name="find_research_papers",
        category=QueryCategory.RESEARCH,
        pattern=_compile(
            r"\b(?:find|search\s+for|look\s+up|list|show|recommend)\s+"
            r"(?:me\s+)?(?:some\s+|the\s+)?"
            r"(?:recent\s+|latest\s+|new\s+)?"
            r"(?:research\s+papers?|academic\s+papers?|scientific\s+studies|arxiv\s+papers?|whitepapers?)\b"
        ),
        weight=0.88,
    ),
    ClassificationRule(
        name="state_of_the_art_query",
        category=QueryCategory.RESEARCH,
        pattern=_compile(r"\b(?:state[- ]of[- ]the[- ]art|sota)\s+(?:in|on|for)\b"),
        weight=0.78,
    ),
    # Live / changing current information
    ClassificationRule(
        name="live_scores_and_sports",
        category=QueryCategory.CURRENT_INFO,
        pattern=_compile(
            r"\b(?:current|live|latest|today'?s|tonight'?s|yesterday'?s)\s+(?:\w+\s+){0,3}"
            r"(?:scores?|standings?|rankings?|match\s+results?|fixtures?|schedule|winner|results?)\b"
        ),
        weight=0.9,
    ),
    ClassificationRule(
        name="live_prices_and_rates",
        category=QueryCategory.CURRENT_INFO,
        pattern=_compile(
            r"\b(?:current|live|latest|today'?s)\s+(?:\w+\s+){0,3}"
            r"(?:stock\s+price|share\s+price|price|prices|value|exchange\s+rate|"
            r"interest\s+rate|market\s+cap|index|aqi|weather|forecast|temperature|"
            r"traffic|status|outage|availability)\b"
        ),
        weight=0.9,
    ),
    ClassificationRule(
        name="explicit_market_price_lookup",
        category=QueryCategory.CURRENT_INFO,
        pattern=_compile(
            r"\b(?:stock\s+price|share\s+price|crypto\s+price|bitcoin\s+price|btc\s+price|"
            r"eth\s+price|gold\s+price|oil\s+price|exchange\s+rate)\s+"
            r"(?:of|for|today|now|right\s+now)\b"
        ),
        weight=0.88,
    ),
    ClassificationRule(
        name="weather_lookup",
        category=QueryCategory.CURRENT_INFO,
        pattern=_compile(
            r"\b(?:weather|forecast)\s+(?:in|for|at|today|tomorrow|this\s+week|right\s+now)\b|"
            r"\bwhat(?:'s|\s+is)\s+the\s+weather\b"
        ),
        weight=0.9,
    ),
    ClassificationRule(
        name="current_version_or_release",
        category=QueryCategory.CURRENT_INFO,
        pattern=_compile(
            r"\b(?:current|latest|newest)\s+(?:\w+\s+){0,2}"
            r"(?:version|release|release\s+notes|model|patch|edition)\s+(?:of|for)\b|"
            r"\b(?:latest|newest)\s+\w+(?:\s+\w+)?\s+(?:release|version)\b"
        ),
        weight=0.85,
    ),
    ClassificationRule(
        name="current_officeholder_or_fact",
        category=QueryCategory.CURRENT_INFO,
        pattern=_compile(
            r"\bwho\s+is\s+the\s+(?:current|new|sitting|latest)\s+|"
            r"\bwho\s+won\s+(?:the\s+)?(?:latest|current|recent|today'?s|yesterday'?s|last\s+night'?s|202[5-9]|203\d)\b"
        ),
        weight=0.88,
    ),
    ClassificationRule(
        name="realtime_temporal_cue",
        category=QueryCategory.CURRENT_INFO,
        pattern=_compile(
            r"\b(?:right\s+now|as\s+of\s+today|as\s+of\s+now|currently|up[- ]to[- ]date|real[- ]time)\b"
        ),
        weight=0.65,
    ),
    ClassificationRule(
        name="recent_year_or_window",
        category=QueryCategory.CURRENT_INFO,
        pattern=_compile(
            r"\b(?:this\s+(?:week|month|year)|last\s+(?:week|month)|"
            r"past\s+(?:few\s+)?(?:days|weeks|months)|"
            r"(?:in|for|during|since)\s+(?:202[5-9]|203\d))\b"
        ),
        weight=0.62,
    ),
)


# Strong direct-intent suppressors prevent coding, calculation, and creative
# requests from triggering unnecessary web searches (unless an override rule
# such as explicit source requests or explicit web-search commands matches).
DEFAULT_SUPPRESSOR_RULES: tuple[ClassificationRule, ...] = (
    ClassificationRule(
        name="coding_request",
        category=QueryCategory.DIRECT,
        pattern=_compile(
            r"\b(?:write|implement|create|build|generate|refactor|debug|fix|optimize)\s+"
            r"(?:a\s+|an\s+|me\s+a\s+|this\s+|the\s+)?"
            r"(?:python|javascript|typescript|js|ts|java|c\+\+|c#|go|rust|sql|bash|shell|html|css|regex|"
            r"function|method|class|script|program|code|snippet|algorithm|query|api\s+endpoint|unit\s+test|bug|error)\b|"
            r"\bhow\s+(?:do\s+i|to|can\s+i)\s+(?:print|parse|sort|reverse|implement|write|create|format|"
            r"convert|calculate|iterate|check|find|get|read|delete|update)\b.+\bin\s+"
            r"(?:python|javascript|typescript|java|c\+\+|c#|go|rust|sql|bash|html|css)\b|"
            r"\b(?:time|space)\s+complexity\b|"
            r"\b(?:debug|fix)\s+this\b"
        ),
        weight=0.85,
    ),
    ClassificationRule(
        name="calculation_request",
        category=QueryCategory.DIRECT,
        pattern=_compile(
            r"^(?:calculate|compute|solve|evaluate|simplify|differentiate|integrate|convert)\b"
        ),
        weight=0.85,
    ),
    ClassificationRule(
        name="creative_writing_request",
        category=QueryCategory.DIRECT,
        pattern=_compile(
            r"^(?:write|compose|draft|create|tell|invent)\s+"
            r"(?:me\s+)?(?:a\s+|an\s+|some\s+)?"
            r"(?:short\s+)?(?:poem|haiku|sonnet|story|essay|song|lyrics|joke|fable|"
            r"dialogue|script|letter|email|cover\s+letter|slogan|tagline|speech|riddle)\b"
        ),
        weight=0.85,
    ),
)

# General educational / conceptual markers strengthen DIRECT classification when
# no search signals match, without overriding genuine live/news/research hits.
DEFAULT_EDUCATIONAL_RULES: tuple[ClassificationRule, ...] = (
    ClassificationRule(
        name="educational_explain",
        category=QueryCategory.DIRECT,
        pattern=_compile(
            r"^(?:explain|define|describe|summarize|compare|contrast|teach\s+me|"
            r"what\s+(?:is|are|does|do)|how\s+(?:does|do)|why\s+(?:is|are|does|do)|"
            r"difference\s+between|what\s+is\s+the\s+difference\s+between)\b"
        ),
        weight=0.75,
    ),
)


def _normalize_query_text(query: str) -> str:
    translated = query.translate(_APOSTROPHE_TRANSLATION)
    return _WHITESPACE_RE.sub(" ", translated).strip()


def _select_search_category(matched: Sequence[ClassificationRule]) -> QueryCategory:
    best_rule = max(
        matched,
        key=lambda rule: (
            _SEARCH_CATEGORY_PRIORITY.get(rule.category, 0),
            rule.weight,
        ),
    )
    return best_rule.category


def _compute_confidence(matched: Sequence[ClassificationRule]) -> float:
    if not matched:
        return 0.65
    highest = max(rule.weight for rule in matched)
    bonus = min(0.08, 0.03 * (len(matched) - 1))
    return round(min(0.98, highest + bonus), 2)


class RuleBasedQueryClassifier(QueryClassifier):
    """Fast, deterministic classifier backed by extensible regex rules."""

    def __init__(
        self,
        *,
        search_rules: Sequence[ClassificationRule] = DEFAULT_SEARCH_RULES,
        suppressor_rules: Sequence[ClassificationRule] = DEFAULT_SUPPRESSOR_RULES,
        educational_rules: Sequence[ClassificationRule] = DEFAULT_EDUCATIONAL_RULES,
        extra_search_rules: Sequence[ClassificationRule] = (),
        extra_suppressor_rules: Sequence[ClassificationRule] = (),
        max_query_length: int = MAX_QUERY_LENGTH,
    ) -> None:
        if isinstance(max_query_length, bool) or not isinstance(max_query_length, int):
            raise ValueError("max_query_length must be a positive integer.")  # noqa: TRY004
        if max_query_length < 1:
            raise ValueError("max_query_length must be a positive integer.")
        self._search_rules: tuple[ClassificationRule, ...] = (
            *tuple(search_rules),
            *tuple(extra_search_rules),
        )
        self._suppressor_rules: tuple[ClassificationRule, ...] = (
            *tuple(suppressor_rules),
            *tuple(extra_suppressor_rules),
        )
        self._educational_rules: tuple[ClassificationRule, ...] = tuple(
            educational_rules
        )
        self._max_query_length = max_query_length

    @property
    def classifier_name(self) -> str:
        return "rule_based"

    def _guard_input(
        self, query: object
    ) -> tuple[str | None, ClassificationResult | None]:
        if not isinstance(query, str):
            return None, ClassificationResult(
                needs_search=False,
                category=QueryCategory.DIRECT,
                requires_sources=False,
                confidence=1.0,
                reason="invalid_query",
            )
        if "\x00" in query:
            return None, ClassificationResult(
                needs_search=False,
                category=QueryCategory.DIRECT,
                requires_sources=False,
                confidence=1.0,
                reason="invalid_query",
            )
        normalized = _normalize_query_text(query)
        if not normalized:
            return None, ClassificationResult(
                needs_search=False,
                category=QueryCategory.DIRECT,
                requires_sources=False,
                confidence=1.0,
                reason="empty_query",
            )
        if len(normalized) > self._max_query_length:
            return None, ClassificationResult(
                needs_search=False,
                category=QueryCategory.DIRECT,
                requires_sources=False,
                confidence=1.0,
                reason="query_too_long",
            )
        return normalized, None

    def classify(self, query: object) -> ClassificationResult:
        """Classify ``query`` deterministically into direct or search categories.

        Empty, whitespace-only, overlong, or non-string inputs safely return a
        direct-answer result without raising or triggering search.
        """
        normalized, guard_result = self._guard_input(query)
        if guard_result is not None or normalized is None:
            return guard_result  # type: ignore[return-value]

        if _PURE_MATH_RE.fullmatch(normalized):
            return ClassificationResult(
                needs_search=False,
                category=QueryCategory.DIRECT,
                requires_sources=False,
                confidence=0.95,
                reason="calculation_expression",
                matched_rules=("pure_math_expression",),
            )

        matched_search = [
            rule for rule in self._search_rules if rule.pattern.search(normalized)
        ]
        matched_suppressors = [
            rule for rule in self._suppressor_rules if rule.pattern.search(normalized)
        ]
        matched_educational = [
            rule for rule in self._educational_rules if rule.pattern.search(normalized)
        ]

        requires_sources = any(rule.requires_sources for rule in matched_search)
        has_override = any(rule.override_direct_intent for rule in matched_search)

        if matched_search and (has_override or not matched_suppressors):
            category = (
                QueryCategory.SOURCES
                if requires_sources
                else _select_search_category(matched_search)
            )
            reason = (
                "explicit_sources_request"
                if requires_sources
                else f"{category.value}_signal"
            )
            return ClassificationResult(
                needs_search=True,
                category=category,
                requires_sources=requires_sources,
                confidence=_compute_confidence(matched_search),
                reason=reason,
                matched_rules=tuple(rule.name for rule in matched_search),
            )

        if matched_search and matched_suppressors:
            return ClassificationResult(
                needs_search=False,
                category=QueryCategory.DIRECT,
                requires_sources=False,
                confidence=_compute_confidence(matched_suppressors),
                reason="suppressed_by_direct_intent",
                matched_rules=tuple(rule.name for rule in matched_suppressors),
            )

        direct_matches = [*matched_suppressors, *matched_educational]
        if direct_matches:
            return ClassificationResult(
                needs_search=False,
                category=QueryCategory.DIRECT,
                requires_sources=False,
                confidence=_compute_confidence(direct_matches),
                reason="direct_intent",
                matched_rules=tuple(rule.name for rule in direct_matches),
            )

        return ClassificationResult(
            needs_search=False,
            category=QueryCategory.DIRECT,
            requires_sources=False,
            confidence=0.6,
            reason="default_direct",
            matched_rules=(),
        )


_DEFAULT_CLASSIFIER = RuleBasedQueryClassifier()


def classify_query(query: object) -> ClassificationResult:
    """Classify a query using the default deterministic RuleBasedQueryClassifier."""
    return _DEFAULT_CLASSIFIER.classify(query)

"""Unit tests for the deterministic query classifier."""

from __future__ import annotations

import re
import socket
from unittest.mock import patch

import pytest

from app.services.search.base import MAX_QUERY_LENGTH
from app.services.search.classifier import (
    ClassificationResult,
    ClassificationRule,
    QueryCategory,
    QueryClassifier,
    RuleBasedQueryClassifier,
    classify_query,
)

# ---------------------------------------------------------------------------
# Required prompt examples
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected_needs_search", "expected_category", "expected_sources"),
    [
        ("Explain binary search.", False, QueryCategory.DIRECT, False),
        ("What is Python?", False, QueryCategory.DIRECT, False),
        ("Latest AI developments.", True, QueryCategory.NEWS, False),
        ("Current ICC cricket score.", True, QueryCategory.CURRENT_INFO, False),
        ("Today's stock market news.", True, QueryCategory.NEWS, False),
        (
            "Find recent research papers about AI agents.",
            True,
            QueryCategory.RESEARCH,
            False,
        ),
        (
            "Give me sources for the latest Gemini updates.",
            True,
            QueryCategory.SOURCES,
            True,
        ),
    ],
)
def test_prompt_examples(
    query: str,
    expected_needs_search: bool,
    expected_category: QueryCategory,
    expected_sources: bool,
) -> None:
    result = classify_query(query)

    assert result.needs_search is expected_needs_search
    assert result.category is expected_category
    assert result.requires_sources is expected_sources
    assert 0.0 <= result.confidence <= 1.0
    assert result.reason != ""


# ---------------------------------------------------------------------------
# Positive search cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected_category"),
    [
        ("Breaking news in Europe", QueryCategory.NEWS),
        ("What happened in tech today?", QueryCategory.NEWS),
        ("Yesterday's top headlines", QueryCategory.NEWS),
        ("Recent announcements from Google", QueryCategory.NEWS),
        ("Today\u2019s stock market news.", QueryCategory.NEWS),
        ("Recent studies on quantum error correction", QueryCategory.RESEARCH),
        ("Latest benchmarks for small language models", QueryCategory.RESEARCH),
        ("Show me arxiv papers about diffusion models", QueryCategory.RESEARCH),
        ("State of the art in robotics navigation", QueryCategory.RESEARCH),
        ("What is the weather in Mumbai today?", QueryCategory.CURRENT_INFO),
        ("What's the weather in London?", QueryCategory.CURRENT_INFO),
        ("Current Bitcoin price", QueryCategory.CURRENT_INFO),
        ("Stock price of Apple right now", QueryCategory.CURRENT_INFO),
        ("Who is the current CEO of Microsoft?", QueryCategory.CURRENT_INFO),
        ("What is the latest version of FastAPI?", QueryCategory.CURRENT_INFO),
        ("Live football standings", QueryCategory.CURRENT_INFO),
        ("Who won yesterday's match?", QueryCategory.CURRENT_INFO),
        ("Search the web for FastAPI lifespan hooks", QueryCategory.CURRENT_INFO),
        ("Check online if GitHub is having an outage", QueryCategory.CURRENT_INFO),
        ("Events in 2026", QueryCategory.CURRENT_INFO),
    ],
)
def test_positive_search_classifications(
    query: str,
    expected_category: QueryCategory,
) -> None:
    result = classify_query(query)

    assert result.needs_search is True
    assert result.category is expected_category
    assert result.requires_sources is False
    assert result.matched_rules


@pytest.mark.parametrize(
    "query",
    [
        "Cite your sources for the causes of inflation.",
        "Explain HTTP/3 with official links.",
        "Provide reliable references for machine learning basics.",
        "Can you fact-check this claim about solar panels?",
        "Where can I verify this statistic?",
        "Give me source links for the latest Python release.",
        "Include external sources on WebAssembly.",
    ],
)
def test_explicit_source_requests(query: str) -> None:
    result = classify_query(query)

    assert result.needs_search is True
    assert result.category is QueryCategory.SOURCES
    assert result.requires_sources is True
    assert result.matched_rules


# ---------------------------------------------------------------------------
# Negative cases (must stay DIRECT without web search)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        # Educational explanations
        "Explain photosynthesis.",
        "What is the capital of France?",
        "Describe how TCP three-way handshake works.",
        "Compare REST and GraphQL.",
        "What is the difference between a list and a tuple?",
        "Who invented the telephone?",
        # Programming & tricky word overlaps
        "Write a Python function to reverse a string.",
        "How do I print today's date in Python?",
        "Write a SQL query to get the latest order for each customer.",
        "Write a Python script to fetch the current stock price.",
        "Debug this TypeError in JavaScript.",
        "Explain electric current and voltage.",
        "Explain the current pointer in a linked list.",
        "What is the time complexity of merge sort?",
        "Explain open source software licensing.",
        "What is a source code repository?",
        "Explain pass by reference in C++.",
        "What does the new keyword do in Java?",
        # Calculations & math
        "Calculate 25% of 840.",
        "Solve 2x + 5 = 15.",
        "Convert 100 meters to feet.",
        "2 + 2 * (10 - 3)",
        "144 / 12",
        # Creative writing
        "Write a poem about today's sunrise.",
        "Write a poem about today's stock market news.",
        "Tell me a short story about a robot.",
        "Draft a polite email requesting leave.",
        "Write a haiku about winter.",
        # Conversational / general
        "Hello!",
        "Thank you so much.",
        "Can you summarize what we discussed?",
    ],
)
def test_negative_direct_classifications(query: str) -> None:
    result = classify_query(query)

    assert result.needs_search is False
    assert result.category is QueryCategory.DIRECT
    assert result.requires_sources is False


def test_direct_intent_suppression_preserves_override_rules() -> None:
    # Creative writing still yields to explicit source requests.
    sourced = classify_query(
        "Write a short essay about renewable energy and provide reliable sources."
    )
    assert sourced.needs_search is True
    assert sourced.category is QueryCategory.SOURCES
    assert sourced.requires_sources is True

    # Coding prompt with explicit web-search command still triggers search.
    web_cmd = classify_query("Write a Python note and search the web for PEP 750.")
    assert web_cmd.needs_search is True
    assert web_cmd.category is QueryCategory.CURRENT_INFO


# ---------------------------------------------------------------------------
# Edge cases & safe handling of empty / malformed inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected_reason"),
    [
        ("", "empty_query"),
        ("   ", "empty_query"),
        ("\n\t\r", "empty_query"),
        (None, "invalid_query"),
        (123, "invalid_query"),
        (True, "invalid_query"),
        (3.14, "invalid_query"),
        (b"latest news", "invalid_query"),
        (["latest", "news"], "invalid_query"),
        ({"query": "latest news"}, "invalid_query"),
        ("latest\x00news", "invalid_query"),
        ("x" * (MAX_QUERY_LENGTH + 1), "query_too_long"),
    ],
)
def test_empty_and_malformed_inputs_fail_safely(
    query: object,
    expected_reason: str,
) -> None:
    result = classify_query(query)

    assert result.needs_search is False
    assert result.category is QueryCategory.DIRECT
    assert result.requires_sources is False
    assert result.confidence == 1.0
    assert result.reason == expected_reason
    assert result.matched_rules == ()


def test_whitespace_and_case_normalization() -> None:
    result = classify_query("   LaTeSt   \n\t  AI   DEVELOPMENTS.  ")

    assert result.needs_search is True
    assert result.category is QueryCategory.NEWS


def test_classification_is_deterministic_and_offline() -> None:
    def _fail_network(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("QueryClassifier must not open network connections.")

    query = "Give me sources for the latest Gemini updates."
    with patch.object(socket, "create_connection", side_effect=_fail_network):
        first = classify_query(query)
        second = classify_query(query)

    assert first == second


# ---------------------------------------------------------------------------
# Contracts, validation, and extensibility
# ---------------------------------------------------------------------------


def test_classification_result_is_immutable_and_validates_fields() -> None:
    result = ClassificationResult(
        needs_search=True,
        category=QueryCategory.NEWS,
        requires_sources=False,
        confidence=0.9,
        reason="news_signal",
        matched_rules=["rule_a"],
    )
    assert isinstance(result.matched_rules, tuple)
    assert result.matched_rules == ("rule_a",)

    with pytest.raises(AttributeError):
        result.needs_search = False  # type: ignore[misc]

    with pytest.raises(ValueError, match="confidence"):
        ClassificationResult(
            needs_search=False,
            category=QueryCategory.DIRECT,
            confidence=1.5,
        )

    with pytest.raises(ValueError, match="confidence"):
        ClassificationResult(
            needs_search=False,
            category=QueryCategory.DIRECT,
            confidence=True,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="confidence"):
        ClassificationResult(
            needs_search=False,
            category=QueryCategory.DIRECT,
            confidence=float("nan"),
        )

    with pytest.raises(ValueError, match="matched_rules"):
        ClassificationResult(
            needs_search=False,
            category=QueryCategory.DIRECT,
            matched_rules="rule_a",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="QueryCategory"):
        ClassificationResult(
            needs_search=False,
            category="news",  # type: ignore[arg-type]
        )


def test_classification_rule_validates_fields() -> None:
    with pytest.raises(ValueError, match="empty"):
        ClassificationRule(
            name="  ",
            category=QueryCategory.NEWS,
            pattern=re.compile("news"),
        )

    with pytest.raises(ValueError, match="regular expression"):
        ClassificationRule(
            name="bad_pattern",
            category=QueryCategory.NEWS,
            pattern="news",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="confidence"):
        ClassificationRule(
            name="bad_weight",
            category=QueryCategory.NEWS,
            pattern=re.compile("news"),
            weight=-0.2,
        )


def test_query_classifier_abc_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        QueryClassifier()  # type: ignore[abstract]


def test_rule_based_classifier_validates_max_query_length() -> None:
    for bad_length in (0, -5, True, False, "100"):
        with pytest.raises(ValueError, match="max_query_length"):
            RuleBasedQueryClassifier(max_query_length=bad_length)  # type: ignore[arg-type]


def test_classifier_supports_extra_custom_rules() -> None:
    custom_classifier = RuleBasedQueryClassifier(
        extra_search_rules=(
            ClassificationRule(
                name="custom_flight_status",
                category=QueryCategory.CURRENT_INFO,
                pattern=re.compile(r"\bflight\s+status\b", re.IGNORECASE),
                weight=0.9,
            ),
        ),
        extra_suppressor_rules=(
            ClassificationRule(
                name="custom_mock_data",
                category=QueryCategory.DIRECT,
                pattern=re.compile(r"\bmock\s+flight\s+status\b", re.IGNORECASE),
                weight=0.9,
            ),
        ),
    )

    assert custom_classifier.classifier_name == "rule_based"

    live = custom_classifier.classify("Check flight status for AI 101")
    assert live.needs_search is True
    assert live.category is QueryCategory.CURRENT_INFO
    assert "custom_flight_status" in live.matched_rules

    mocked = custom_classifier.classify("Give me mock flight status JSON")
    assert mocked.needs_search is False
    assert mocked.category is QueryCategory.DIRECT
    assert mocked.reason == "suppressed_by_direct_intent"


def test_custom_query_classifier_subclass() -> None:
    class AlwaysDirectClassifier(QueryClassifier):
        @property
        def classifier_name(self) -> str:
            return "always_direct"

        def classify(self, query: object) -> ClassificationResult:
            return ClassificationResult(
                needs_search=False,
                category=QueryCategory.DIRECT,
                confidence=1.0,
                reason="forced_direct",
            )

    classifier = AlwaysDirectClassifier()
    assert isinstance(classifier, QueryClassifier)
    assert classifier.classifier_name == "always_direct"
    assert classifier.classify("Latest news").needs_search is False


def test_query_category_values_are_strings() -> None:
    assert QueryCategory.DIRECT == "direct"
    assert QueryCategory.CURRENT_INFO == "current_info"
    assert QueryCategory.NEWS == "news"
    assert QueryCategory.RESEARCH == "research"
    assert QueryCategory.SOURCES == "sources"
    assert isinstance(QueryCategory.NEWS, str)

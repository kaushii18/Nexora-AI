"""Chat orchestration service connecting query classification, search, and AI generation."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from app.schemas.chat import ChatMessage
from app.services.ai import AIProvider, ChatResult
from app.services.search import SearchProvider, SearchResponse
from app.services.search.classifier import (
    ClassificationResult,
    QueryCategory,
    QueryClassifier,
    classify_query,
)

logger = logging.getLogger(__name__)

DEFAULT_SEARCH_MAX_RESULTS = 5


@dataclass(frozen=True, slots=True)
class ChatOrchestrationResult:
    """Internal result retaining AI output, classification, and optional search data."""

    chat_result: ChatResult
    classification: ClassificationResult
    search_response: SearchResponse | None = None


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

    Retrieved search results are preserved on the returned orchestration result
    for downstream prompt grounding in Task 5 without being injected here.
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
    if should_search and search_provider.provider_name != "none":
        search_response = await search_provider.search(
            cleaned_message,
            max_results=search_max_results,
        )
        search_executed = True

    logger.debug(
        "Chat routing decision (category=%s, needs_search=%s, search_executed=%s, "
        "search_provider=%s, result_count=%d)",
        classification.category.value,
        classification.needs_search,
        search_executed,
        search_provider.provider_name,
        len(search_response.results) if search_response is not None else 0,
    )

    chat_result = await ai_provider.generate_chat_response(
        message=cleaned_message,
        history=history,
        system_prompt=system_prompt,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )

    return ChatOrchestrationResult(
        chat_result=chat_result,
        classification=classification,
        search_response=search_response,
    )

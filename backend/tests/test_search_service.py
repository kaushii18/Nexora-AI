"""Unit tests for the modular search provider service."""

from __future__ import annotations

import asyncio
import socket
from unittest.mock import patch

import pytest

from app.services.search import (
    MAX_SEARCH_RESULTS,
    NullSearchProvider,
    SearchProvider,
    SearchResponse,
    SearchResult,
    UnknownSearchProviderError,
    create_search_provider,
    list_registered_search_providers,
    register_search_provider,
    validate_max_results,
    validate_query,
)
from app.services.search import factory as search_factory


class DummySearchProvider(SearchProvider):
    """Minimal concrete provider used to exercise the SearchProvider contract."""

    def __init__(self, name: str = "dummy") -> None:
        self._name = name

    @property
    def provider_name(self) -> str:
        return self._name

    @property
    def is_configured(self) -> bool:
        return True

    async def search(self, query: str, max_results: int = 5) -> SearchResponse:
        cleaned = validate_query(query)
        limit = validate_max_results(max_results)
        return SearchResponse(
            results=(
                SearchResult(
                    title=f"Result for {cleaned}",
                    url="https://example.com/result",
                    snippet="Example snippet",
                ),
            )[:limit],
            provider=self.provider_name,
        )

    async def aclose(self) -> None:
        return


@pytest.fixture(autouse=True)
def _isolated_search_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Snapshot and restore the global search registry around every test."""
    monkeypatch.setattr(
        search_factory,
        "_SEARCH_REGISTRY",
        dict(search_factory._SEARCH_REGISTRY),
    )


# ---------------------------------------------------------------------------
# SearchResult and SearchResponse contracts
# ---------------------------------------------------------------------------


def test_search_result_creation_with_required_fields() -> None:
    result = SearchResult(
        title="Nexora AI",
        url="https://example.com/nexora",
        snippet="An AI assistant.",
    )

    assert result.title == "Nexora AI"
    assert result.url == "https://example.com/nexora"
    assert result.snippet == "An AI assistant."
    assert result.source is None
    assert result.published_date is None


def test_search_result_optional_fields_and_stripping() -> None:
    result = SearchResult(
        title="  Title  ",
        url="  https://example.com/page  ",
        snippet="  Snippet  ",
        source="  Example  ",
        published_date="  2026-12-28  ",
    )

    assert result.title == "Title"
    assert result.url == "https://example.com/page"
    assert result.snippet == "Snippet"
    assert result.source == "Example"
    assert result.published_date == "2026-12-28"


def test_search_result_blank_optional_fields_become_none() -> None:
    result = SearchResult(
        title="Title",
        url="https://example.com",
        snippet="Snippet",
        source="   ",
        published_date="",
    )

    assert result.source is None
    assert result.published_date is None


def test_search_result_is_immutable() -> None:
    result = SearchResult(
        title="Title",
        url="https://example.com",
        snippet="Snippet",
    )

    with pytest.raises(AttributeError):
        result.title = "Changed"  # type: ignore[misc]


@pytest.mark.parametrize("title", ["", "   ", "\n\t"])
def test_search_result_rejects_blank_title(title: str) -> None:
    with pytest.raises(ValueError, match="title"):
        SearchResult(title=title, url="https://example.com", snippet="Snippet")


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        "example.com",
        "/relative/path",
        "ftp://example.com/file",
        "https://",
        "javascript:alert(1)",
        "https://example.com/\x00",
    ],
)
def test_search_result_rejects_invalid_url(url: str) -> None:
    with pytest.raises(ValueError):
        SearchResult(title="Title", url=url, snippet="Snippet")


@pytest.mark.parametrize("snippet", ["", "   ", "\n\t"])
def test_search_result_rejects_blank_snippet(snippet: str) -> None:
    with pytest.raises(ValueError, match="snippet"):
        SearchResult(title="Title", url="https://example.com", snippet=snippet)


def test_search_result_rejects_null_bytes_in_required_fields() -> None:
    with pytest.raises(ValueError, match="null bytes"):
        SearchResult(title="Ti\x00tle", url="https://example.com", snippet="Snippet")


def test_search_response_creation_and_immutable_collection() -> None:
    results = [
        SearchResult(
            title="One",
            url="https://example.com/1",
            snippet="First",
        ),
    ]
    response = SearchResponse(results=results, provider="dummy")

    assert isinstance(response.results, tuple)
    assert response.results == tuple(results)
    assert response.provider == "dummy"


def test_search_response_rejects_mutable_assignment_and_reassignment() -> None:
    response = SearchResponse(results=(), provider="none")

    with pytest.raises(AttributeError):
        response.provider = "other"  # type: ignore[misc]

    with pytest.raises(AttributeError):
        response.results = ()  # type: ignore[misc]


def test_search_response_rejects_invalid_results_and_provider() -> None:
    with pytest.raises(ValueError):
        SearchResponse(results="not-results", provider="none")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        SearchResponse(results=("not-a-result",), provider="none")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="provider"):
        SearchResponse(results=(), provider="   ")


# ---------------------------------------------------------------------------
# SearchProvider abstract interface
# ---------------------------------------------------------------------------


def test_search_provider_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        SearchProvider()  # type: ignore[abstract]


def test_concrete_search_provider_satisfies_interface() -> None:
    provider = DummySearchProvider()

    assert isinstance(provider, SearchProvider)
    assert provider.provider_name == "dummy"
    assert provider.is_configured is True

    response = asyncio.run(provider.search("nexora ai", max_results=3))
    assert isinstance(response, SearchResponse)
    assert response.provider == "dummy"
    assert len(response.results) == 1

    asyncio.run(provider.aclose())


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_search_provider_rejects_blank_query(query: str) -> None:
    provider = DummySearchProvider()

    with pytest.raises(ValueError, match="query"):
        asyncio.run(provider.search(query))


@pytest.mark.parametrize("max_results", [0, -1, MAX_SEARCH_RESULTS + 1, 1000])
def test_search_provider_rejects_invalid_max_results(max_results: int) -> None:
    provider = DummySearchProvider()

    with pytest.raises(ValueError, match="max_results"):
        asyncio.run(provider.search("nexora ai", max_results=max_results))


@pytest.mark.parametrize("max_results", [True, False])
def test_search_provider_rejects_boolean_max_results(max_results: bool) -> None:
    provider = DummySearchProvider()

    with pytest.raises(ValueError, match="max_results"):
        asyncio.run(provider.search("nexora ai", max_results=max_results))


@pytest.mark.parametrize("max_results", ["5", 1.5, None])
def test_search_provider_rejects_non_integer_max_results(max_results: object) -> None:
    provider = DummySearchProvider()

    with pytest.raises(ValueError, match="max_results"):
        asyncio.run(provider.search("nexora ai", max_results=max_results))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# NullSearchProvider
# ---------------------------------------------------------------------------


def test_null_search_provider_metadata() -> None:
    provider = NullSearchProvider()

    assert isinstance(provider, SearchProvider)
    assert provider.provider_name == "none"
    assert provider.is_configured is True


def test_null_search_provider_requires_no_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for env_name in (
        "SEARCH_API_KEY",
        "GEMINI_API_KEY",
        "TAVILY_API_KEY",
        "BRAVE_API_KEY",
    ):
        monkeypatch.delenv(env_name, raising=False)

    provider = create_search_provider("none")
    assert isinstance(provider, NullSearchProvider)
    assert provider.is_configured is True


def test_null_search_provider_returns_empty_response() -> None:
    provider = NullSearchProvider()

    response = asyncio.run(provider.search("nexora ai", max_results=5))

    assert isinstance(response, SearchResponse)
    assert response.results == ()
    assert response.provider == "none"


def test_null_search_provider_validates_inputs() -> None:
    provider = NullSearchProvider()

    with pytest.raises(ValueError, match="query"):
        asyncio.run(provider.search("   "))

    with pytest.raises(ValueError, match="max_results"):
        asyncio.run(provider.search("nexora ai", max_results=True))


def test_null_search_provider_aclose_is_idempotent() -> None:
    provider = NullSearchProvider()

    async def _close_multiple() -> None:
        await provider.aclose()
        await provider.aclose()
        await provider.aclose()

    asyncio.run(_close_multiple())


def test_null_search_provider_performs_no_network_activity() -> None:
    provider = NullSearchProvider()

    def _fail_network(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("NullSearchProvider must not open network connections.")

    with patch.object(socket, "create_connection", side_effect=_fail_network):
        response = asyncio.run(provider.search("nexora ai", max_results=5))
        asyncio.run(provider.aclose())

    assert response.results == ()


# ---------------------------------------------------------------------------
# Provider registry and factory
# ---------------------------------------------------------------------------


def test_builtin_none_provider_is_registered() -> None:
    assert "none" in list_registered_search_providers()


def test_register_and_create_custom_search_provider() -> None:
    register_search_provider("dummy", DummySearchProvider)

    assert "dummy" in list_registered_search_providers()

    provider = create_search_provider("dummy")
    assert isinstance(provider, DummySearchProvider)

    response = asyncio.run(provider.search("nexora ai"))
    assert response.results[0].title == "Result for nexora ai"


def test_register_search_provider_normalizes_name() -> None:
    register_search_provider("  DuMmY  ", DummySearchProvider)

    assert "dummy" in list_registered_search_providers()
    assert isinstance(create_search_provider("  DUMMY "), DummySearchProvider)


def test_create_search_provider_normalizes_lookup_name() -> None:
    register_search_provider("dummy", DummySearchProvider)

    assert isinstance(create_search_provider("  DUMMY  "), DummySearchProvider)


@pytest.mark.parametrize("name", ["", "   ", "\t\n"])
def test_register_search_provider_rejects_empty_name(name: str) -> None:
    with pytest.raises(ValueError, match="empty"):
        register_search_provider(name, DummySearchProvider)


def test_register_search_provider_rejects_duplicate_name() -> None:
    register_search_provider("dummy", DummySearchProvider)

    with pytest.raises(ValueError, match="already registered"):
        register_search_provider("  DUMMY  ", DummySearchProvider)


def test_register_search_provider_rejects_builtin_duplicate() -> None:
    with pytest.raises(ValueError, match="already registered"):
        register_search_provider("none", DummySearchProvider)


def test_register_search_provider_rejects_non_callable_builder() -> None:
    with pytest.raises(ValueError, match="callable"):
        register_search_provider("dummy", "not-callable")  # type: ignore[arg-type]


def test_register_search_provider_rejects_builder_without_provider_instance() -> None:
    register_search_provider("broken", lambda: object())  # type: ignore[arg-type,return-value]

    with pytest.raises(ValueError, match="SearchProvider"):
        create_search_provider("broken")


def test_create_search_provider_rejects_unknown_provider() -> None:
    with pytest.raises(UnknownSearchProviderError) as exc_info:
        create_search_provider("does-not-exist")

    assert "does-not-exist" in str(exc_info.value)
    assert "none" in str(exc_info.value)


def test_create_search_provider_does_not_substitute_real_provider() -> None:
    register_search_provider("dummy", DummySearchProvider)

    with pytest.raises(UnknownSearchProviderError):
        create_search_provider("missing")

    assert isinstance(create_search_provider("dummy"), DummySearchProvider)


def test_create_search_provider_resolves_disabled_alias() -> None:
    assert isinstance(create_search_provider("disabled"), NullSearchProvider)
    assert isinstance(create_search_provider("  DISABLED  "), NullSearchProvider)
    assert isinstance(create_search_provider("none"), NullSearchProvider)


def test_create_search_provider_rejects_empty_name() -> None:
    with pytest.raises(ValueError, match="empty"):
        create_search_provider("   ")


def test_list_registered_search_providers_has_deterministic_ordering() -> None:
    register_search_provider("zeta", DummySearchProvider)
    register_search_provider("alpha", DummySearchProvider)
    register_search_provider("middle", DummySearchProvider)

    names = list_registered_search_providers()
    assert names == sorted(names)
    assert names == ["alpha", "middle", "none", "tavily", "zeta"]


def test_list_registered_search_providers_does_not_expose_mutable_state() -> None:
    names = list_registered_search_providers()
    names.append("injected")
    names.remove("none")

    assert "injected" not in list_registered_search_providers()
    assert "none" in list_registered_search_providers()


def test_registry_isolated_between_tests_first() -> None:
    register_search_provider("isolation-check", DummySearchProvider)
    assert "isolation-check" in list_registered_search_providers()


def test_registry_isolated_between_tests_second() -> None:
    assert "isolation-check" not in list_registered_search_providers()
    assert "none" in list_registered_search_providers()

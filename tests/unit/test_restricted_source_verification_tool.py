import json
from types import SimpleNamespace
from typing import Any

import pytest

from models.linguistic_models import (
    SourceVerificationRequest,
)
from tools.linguistic import (
    restricted_source_verification_tool,
)


MODEL_NAME = "gemini-2.5-flash"


class FakeGroundedResponse:
    """Mock Gemini grounded-search response."""

    def __init__(
        self,
        *,
        response_data: dict[str, Any] | None = None,
        response_text: str | None = None,
        citations: list[dict[str, str]] | None = None,
        model_dump_error: Exception | None = None,
    ) -> None:
        self.text = (
            response_text
            if response_text is not None
            else json.dumps(
                response_data
                if response_data is not None
                else _supported_claim_data()
            )
        )

        self.citations = (
            citations
            if citations is not None
            else _approved_citations()
        )

        self.model_dump_error = (
            model_dump_error
        )

    def model_dump(
        self,
        *,
        mode: str = "python",
        exclude_none: bool = False,
    ) -> dict[str, Any]:
        """Return Gemini-like grounding metadata."""

        if self.model_dump_error is not None:
            raise self.model_dump_error

        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": self.text,
                                "annotations": (
                                    self.citations
                                ),
                            }
                        ]
                    }
                }
            ]
        }


class FakeModelsClient:
    """Mock Gemini Models API."""

    def __init__(
        self,
        *,
        response_data: dict[str, Any] | None = None,
        response_text: str | None = None,
        citations: list[dict[str, str]] | None = None,
        generate_error: Exception | None = None,
        model_dump_error: Exception | None = None,
    ) -> None:
        self.response_data = response_data
        self.response_text = response_text
        self.citations = citations
        self.generate_error = generate_error
        self.model_dump_error = (
            model_dump_error
        )

        self.generate_calls: list[
            dict[str, Any]
        ] = []

    def generate_content(
        self,
        **kwargs: Any,
    ) -> FakeGroundedResponse:
        """Return one controlled grounded response."""

        self.generate_calls.append(kwargs)

        if self.generate_error is not None:
            raise self.generate_error

        return FakeGroundedResponse(
            response_data=self.response_data,
            response_text=self.response_text,
            citations=self.citations,
            model_dump_error=(
                self.model_dump_error
            ),
        )


class FakeGeminiClient:
    """Mock Gemini client."""

    def __init__(
        self,
        *,
        models_client: FakeModelsClient | None = None,
    ) -> None:
        self.models = (
            models_client
            if models_client is not None
            else FakeModelsClient()
        )


class FakeGeminiError(Exception):
    """Mock Gemini SDK exception with HTTP status."""

    def __init__(
        self,
        message: str,
        status_code: int,
    ) -> None:
        super().__init__(message)

        self.status_code = status_code


def _configure_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provide controlled source-verification settings."""

    fake_settings = SimpleNamespace(
        gemini_linguistic_model=MODEL_NAME,
        gemini_api_version="v1beta",
        linguistic_source_timeout_seconds=20,
        allowed_linguistic_domains=(
            "oed.com",
            "ewave-atlas.org",
            "ice-corpora.net",
            "cambridge.org",
            "academic.oup.com",
            "oup.com",
            "jstor.org",
        ),
        minimum_authoritative_sources=1,
        strong_evidence_source_count=2,
        get_gemini_api_key=(
            lambda: "test-api-key"
        ),
    )

    monkeypatch.setattr(
        restricted_source_verification_tool,
        "get_settings",
        lambda: fake_settings,
    )


def _configure_fake_client(
    monkeypatch: pytest.MonkeyPatch,
    client: FakeGeminiClient,
) -> None:
    """Configure a fake Gemini client."""

    monkeypatch.setattr(
        restricted_source_verification_tool,
        "_create_gemini_client",
        lambda: client,
    )


def _create_request(
    *,
    candidate_id: str = "candidate_1",
    candidate_text: str = "do the needful",
    evidence_type: str = "regional_phrase",
    suggested_varieties: list[str] | None = None,
) -> SourceVerificationRequest:
    """Create one valid source-verification request."""

    return SourceVerificationRequest(
        candidate_id=candidate_id,
        candidate_text=candidate_text,
        evidence_type=evidence_type,
        suggested_varieties=(
            suggested_varieties
            if suggested_varieties is not None
            else [
                "Indian English",
            ]
        ),
    )


def _supported_claim_data() -> dict[str, Any]:
    """Return one supported grounded claim."""

    return {
        "claim_supported": True,
        "supported_varieties": [
            "Indian English",
        ],
        "shared_across_varieties": False,
        "verification_summary": (
            "The expression is documented in Indian "
            "English usage, but it does not prove accent."
        ),
        "exact_supported_claim": (
            "The expression is associated with Indian "
            "English usage."
        ),
        "warnings": [],
    }


def _unsupported_claim_data() -> dict[str, Any]:
    """Return one unsupported claim."""

    return {
        "claim_supported": False,
        "supported_varieties": [],
        "shared_across_varieties": False,
        "verification_summary": (
            "No approved source established a regional "
            "association."
        ),
        "exact_supported_claim": "",
        "warnings": [],
    }


def _citation(
    *,
    url: str,
    title: str,
) -> dict[str, str]:
    """Create one Gemini URL citation."""

    return {
        "type": "url_citation",
        "url": url,
        "title": title,
    }


def _approved_citations() -> list[
    dict[str, str]
]:
    """Return two allowlisted source citations."""

    return [
        _citation(
            url=(
                "https://www.oed.com/"
                "dictionary/example"
            ),
            title=(
                "Oxford English Dictionary"
            ),
        ),
        _citation(
            url=(
                "https://www.cambridge.org/"
                "core/journals/example"
            ),
            title=(
                "Cambridge linguistic study"
            ),
        ),
    ]


def test_source_verification_is_verified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two approved sources should verify the claim."""

    _configure_settings(monkeypatch)

    client = FakeGeminiClient()

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        restricted_source_verification_tool
        .verify_regional_source_claim(
            _create_request()
        )
    )

    assert result.status == "verified"
    assert result.error is None

    assert len(result.verified_sources) == 2

    assert result.supported_varieties == [
        "Indian English",
    ]

    assert (
        result.shared_across_varieties
        is False
    )

    source_domains = {
        source.source_domain
        for source in result.verified_sources
    }

    assert source_domains == {
        "www.oed.com",
        "www.cambridge.org",
    }


def test_one_source_is_partially_verified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One approved source should be partially verified."""

    _configure_settings(monkeypatch)

    models_client = FakeModelsClient(
        citations=[
            _approved_citations()[0],
        ]
    )

    client = FakeGeminiClient(
        models_client=models_client,
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        restricted_source_verification_tool
        .verify_regional_source_claim(
            _create_request()
        )
    )

    assert result.status == (
        "partially_verified"
    )

    assert len(result.verified_sources) == 1
    assert result.error is None


def test_unsupported_claim_is_unverified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A claim rejected by grounded research is unverified."""

    _configure_settings(monkeypatch)

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            response_data=(
                _unsupported_claim_data()
            ),
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        restricted_source_verification_tool
        .verify_regional_source_claim(
            _create_request()
        )
    )

    assert result.status == "unverified"
    assert result.verified_sources == []
    assert result.supported_varieties == []
    assert result.error is None

    assert result.verification_summary


def test_non_allowlisted_sources_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Citations outside the allowlist should be discarded."""

    _configure_settings(monkeypatch)

    citations = [
        _citation(
            url=(
                "https://random-blog.example/"
                "regional-english"
            ),
            title="Random blog",
        ),
    ]

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            citations=citations
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        restricted_source_verification_tool
        .verify_regional_source_claim(
            _create_request()
        )
    )

    assert result.status == "unverified"
    assert result.verified_sources == []

    assert any(
        "not allowlisted"
        in warning.lower()
        for warning in result.warnings
    )


def test_allowlisted_subdomain_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid subdomain of an allowed domain is accepted."""

    _configure_settings(monkeypatch)

    citation = _citation(
        url=(
            "https://dictionary.oed.com/"
            "regional/example"
        ),
        title="OED regional entry",
    )

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            citations=[
                citation,
            ]
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        restricted_source_verification_tool
        .verify_regional_source_claim(
            _create_request()
        )
    )

    assert result.status == (
        "partially_verified"
    )

    assert len(result.verified_sources) == 1

    assert (
        result.verified_sources[0]
        .source_domain
        == "dictionary.oed.com"
    )


def test_lookalike_domain_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hostname merely containing an allowed name is rejected."""

    _configure_settings(monkeypatch)

    citations = [
        _citation(
            url=(
                "https://oed.com.example.org/"
                "fake-entry"
            ),
            title="Lookalike OED source",
        ),
        _citation(
            url=(
                "https://fakeoed.com/"
                "another-entry"
            ),
            title="Fake OED source",
        ),
    ]

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            citations=citations
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        restricted_source_verification_tool
        .verify_regional_source_claim(
            _create_request()
        )
    )

    assert result.status == "unverified"
    assert result.verified_sources == []


def test_duplicate_citations_are_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Duplicate URLs should produce one source record."""

    _configure_settings(monkeypatch)

    citation = _approved_citations()[0]

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            citations=[
                citation,
                dict(citation),
            ]
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        restricted_source_verification_tool
        .verify_regional_source_claim(
            _create_request()
        )
    )

    assert result.status == (
        "partially_verified"
    )

    assert len(result.verified_sources) == 1


def test_shared_varieties_are_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multiple supported varieties should remain explicit."""

    _configure_settings(monkeypatch)

    response_data = _supported_claim_data()

    response_data[
        "supported_varieties"
    ] = [
        "Indian English",
        "South Asian English",
    ]

    response_data[
        "shared_across_varieties"
    ] = True

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            response_data=response_data
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        restricted_source_verification_tool
        .verify_regional_source_claim(
            _create_request()
        )
    )

    assert result.status == "verified"

    assert result.supported_varieties == [
        "Indian English",
        "South Asian English",
    ]

    assert (
        result.shared_across_varieties
        is True
    )


def test_prompt_contains_candidate_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The search prompt should contain only candidate context."""

    _configure_settings(monkeypatch)

    models_client = FakeModelsClient()

    client = FakeGeminiClient(
        models_client=models_client,
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        restricted_source_verification_tool
        .verify_regional_source_claim(
            _create_request(
                candidate_text="do the needful"
            )
        )
    )

    assert result.status == "verified"

    assert len(
        models_client.generate_calls
    ) == 1

    call = models_client.generate_calls[0]

    assert call["model"] == MODEL_NAME

    prompt = call["contents"]

    assert "do the needful" in prompt
    assert "Indian English" in prompt

    assert "full transcript" not in prompt.lower()


def test_empty_grounded_response_is_unverified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty response should be controlled and unverified."""

    _configure_settings(monkeypatch)

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            response_text=""
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        restricted_source_verification_tool
        .verify_regional_source_claim(
            _create_request()
        )
    )

    assert result.status == "unverified"
    assert result.error is None

    assert any(
        "no grounded"
        in warning.lower()
        for warning in result.warnings
    )


def test_invalid_json_is_unverified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid grounded claim JSON should be controlled."""

    _configure_settings(monkeypatch)

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            response_text=(
                "This is not valid JSON."
            )
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        restricted_source_verification_tool
        .verify_regional_source_claim(
            _create_request()
        )
    )

    assert result.status == "unverified"
    assert result.error is None

    assert any(
        "unusable structure"
        in warning.lower()
        for warning in result.warnings
    )


def test_grounding_metadata_failure_is_unverified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unserializable metadata should not crash the tool."""

    _configure_settings(monkeypatch)

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            model_dump_error=RuntimeError(
                "Metadata serialization failed"
            )
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        restricted_source_verification_tool
        .verify_regional_source_claim(
            _create_request()
        )
    )

    assert result.status == "unverified"
    assert result.error is None

    assert any(
        "could not be serialized"
        in warning.lower()
        for warning in result.warnings
    )


def test_no_citations_is_unverified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Supported text without citations should be unverified."""

    _configure_settings(monkeypatch)

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            citations=[],
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        restricted_source_verification_tool
        .verify_regional_source_claim(
            _create_request()
        )
    )

    assert result.status == "unverified"
    assert result.verified_sources == []

    assert any(
        "minimum authoritative-source"
        in warning.lower()
        for warning in result.warnings
    )


@pytest.mark.parametrize(
    (
        "status_code",
        "expected_error_code",
        "expected_retryable",
    ),
    [
        (
            400,
            "RESEARCH_REQUEST_INVALID",
            False,
        ),
        (
            401,
            "AUTHENTICATION_FAILED",
            False,
        ),
        (
            403,
            "PERMISSION_DENIED",
            False,
        ),
        (
            404,
            "LINGUISTIC_MODEL_UNAVAILABLE",
            False,
        ),
        (
            429,
            "SOURCE_RETRIEVAL_FAILED",
            True,
        ),
        (
            500,
            "SOURCE_RETRIEVAL_FAILED",
            True,
        ),
        (
            503,
            "SOURCE_RETRIEVAL_FAILED",
            True,
        ),
    ],
)
def test_grounding_errors_are_classified(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    expected_error_code: str,
    expected_retryable: bool,
) -> None:
    """Grounding API failures should be classified."""

    _configure_settings(monkeypatch)

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            generate_error=FakeGeminiError(
                message=(
                    "Grounding failed with "
                    f"HTTP {status_code}"
                ),
                status_code=status_code,
            )
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        restricted_source_verification_tool
        .verify_regional_source_claim(
            _create_request()
        )
    )

    expected_status = (
        "retryable_failure"
        if expected_retryable
        else "terminal_failure"
    )

    assert result.status == expected_status
    assert result.error is not None

    assert (
        result.error.error_code
        == expected_error_code
    )

    assert (
        result.error.retryable
        is expected_retryable
    )


def test_timeout_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Timeout failures should be retryable."""

    _configure_settings(monkeypatch)

    client = FakeGeminiClient(
        models_client=FakeModelsClient(
            generate_error=TimeoutError(
                "Grounding request timed out"
            )
        )
    )

    _configure_fake_client(
        monkeypatch,
        client,
    )

    result = (
        restricted_source_verification_tool
        .verify_regional_source_claim(
            _create_request()
        )
    )

    assert result.status == (
        "retryable_failure"
    )

    assert result.error is not None

    assert (
        result.error.error_code
        == "SOURCE_RETRIEVAL_TIMEOUT"
    )

    assert result.error.retryable is True


def test_missing_api_key_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing Gemini API key should be terminal."""

    _configure_settings(monkeypatch)

    def raise_missing_key() -> None:
        raise ValueError(
            "GEMINI_API_KEY is not configured."
        )

    monkeypatch.setattr(
        restricted_source_verification_tool,
        "_create_gemini_client",
        raise_missing_key,
    )

    result = (
        restricted_source_verification_tool
        .verify_regional_source_claim(
            _create_request()
        )
    )

    assert result.status == (
        "terminal_failure"
    )

    assert result.error is not None

    assert (
        result.error.error_code
        == "GEMINI_API_KEY_MISSING"
    )

    assert result.error.retryable is False
import logging
import re
from typing import Any

from google import genai
from google.genai import types
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
)

from config.settings import get_settings
from models.error_models import (
    LinguisticAnalysisErrorCode,
    create_linguistic_analysis_error,
)
from models.linguistic_models import (
    ContentContext,
    LinguisticCandidate,
    LinguisticCandidateRequest,
    LinguisticCandidateResult,
)
from prompts.linguistic_candidate_prompt import (
    LINGUISTIC_CANDIDATE_SYSTEM_INSTRUCTION,
    build_linguistic_candidate_prompt,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = "gemini_linguistic_candidate_tool"

RETRYABLE_STATUS_CODES = {
    408,
    429,
    500,
    502,
    503,
    504,
}


class GeminiCandidateResponse(BaseModel):
    """Structured response expected from Gemini."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    detected_content_context: ContentContext = (
        "unknown"
    )

    context_explanation: str | None = Field(
        default=None,
        max_length=2000,
    )

    candidates: list[LinguisticCandidate] = Field(
        default_factory=list,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )


def _failure_result(
    *,
    model_name: str,
    error_code: LinguisticAnalysisErrorCode,
    message: str,
    user_message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> LinguisticCandidateResult:
    """Create a failed candidate-extraction result."""

    error = create_linguistic_analysis_error(
        component=COMPONENT_NAME,
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=retryable,
        details=details,
    )

    return LinguisticCandidateResult(
        status=(
            "retryable_failure"
            if retryable
            else "terminal_failure"
        ),
        provider="gemini",
        model_name=model_name,
        error=error,
    )


def _create_gemini_client() -> genai.Client:
    """Create the configured Gemini client."""

    settings = get_settings()

    return genai.Client(
        api_key=settings.get_gemini_api_key(),
        http_options=types.HttpOptions(
            api_version=settings.gemini_api_version,
            timeout=(
                settings
                .linguistic_analysis_timeout_seconds
                * 1000
            ),
        ),
    )


def _get_http_status_code(
    exception: Exception,
) -> int | None:
    """Extract an HTTP status code from an SDK exception."""

    for attribute_name in (
        "status_code",
        "code",
    ):
        value = getattr(
            exception,
            attribute_name,
            None,
        )

        if isinstance(value, int):
            return value

    response = getattr(
        exception,
        "response",
        None,
    )

    response_status = getattr(
        response,
        "status_code",
        None,
    )

    if isinstance(response_status, int):
        return response_status

    match = re.search(
        r"(?:error code|status code|http)"
        r"[^\d]*(\d{3})",
        str(exception),
        flags=re.IGNORECASE,
    )

    if match:
        return int(match.group(1))

    return None


def _sanitize_exception_message(
    exception: Exception,
    maximum_length: int = 1000,
) -> str:
    """Return a bounded exception message."""

    message = str(exception).strip()

    if not message:
        message = type(exception).__name__

    if len(message) > maximum_length:
        message = (
            message[:maximum_length]
            + "... [truncated]"
        )

    return message


def _classify_gemini_error(
    *,
    exception: Exception,
    model_name: str,
) -> LinguisticCandidateResult:
    """Convert Gemini SDK errors into controlled errors."""

    status_code = _get_http_status_code(
        exception
    )

    message = _sanitize_exception_message(
        exception
    )

    normalized_message = message.lower()

    details: dict[str, Any] = {
        "exception_type": (
            type(exception).__name__
        ),
    }

    if status_code is not None:
        details["status_code"] = status_code

    if status_code == 400:
        return _failure_result(
            model_name=model_name,
            error_code=(
                LinguisticAnalysisErrorCode
                .INVALID_REQUEST
            ),
            message=message,
            user_message=(
                "Gemini rejected the linguistic-analysis "
                "request."
            ),
            retryable=False,
            details=details,
        )

    if status_code == 401:
        return _failure_result(
            model_name=model_name,
            error_code=(
                LinguisticAnalysisErrorCode
                .AUTHENTICATION_FAILED
            ),
            message=message,
            user_message=(
                "Gemini authentication failed. Check the "
                "configured API key."
            ),
            retryable=False,
            details=details,
        )

    if status_code == 403:
        return _failure_result(
            model_name=model_name,
            error_code=(
                LinguisticAnalysisErrorCode
                .PERMISSION_DENIED
            ),
            message=message,
            user_message=(
                "The configured Gemini project does not "
                "have permission to perform linguistic "
                "analysis."
            ),
            retryable=False,
            details=details,
        )

    if status_code == 404 or (
        "model" in normalized_message
        and "not found" in normalized_message
    ):
        return _failure_result(
            model_name=model_name,
            error_code=(
                LinguisticAnalysisErrorCode
                .LINGUISTIC_MODEL_UNAVAILABLE
            ),
            message=message,
            user_message=(
                "The configured Gemini linguistic model "
                "is unavailable."
            ),
            retryable=False,
            details=details,
        )

    if status_code == 429:
        return _failure_result(
            model_name=model_name,
            error_code=(
                LinguisticAnalysisErrorCode
                .LINGUISTIC_ANALYSIS_RATE_LIMITED
            ),
            message=message,
            user_message=(
                "Gemini temporarily rate-limited the "
                "linguistic-analysis request."
            ),
            retryable=True,
            details=details,
        )

    is_timeout = bool(
        "timeout" in normalized_message
        or "timed out" in normalized_message
    )

    if (
        status_code in RETRYABLE_STATUS_CODES
        or is_timeout
        or "connection reset" in normalized_message
        or "temporarily unavailable"
        in normalized_message
    ):
        error_code = (
            LinguisticAnalysisErrorCode
            .LINGUISTIC_ANALYSIS_TIMEOUT
            if is_timeout
            else LinguisticAnalysisErrorCode
            .LINGUISTIC_API_FAILED
        )

        return _failure_result(
            model_name=model_name,
            error_code=error_code,
            message=message,
            user_message=(
                "Gemini linguistic analysis failed "
                "temporarily and can be retried."
            ),
            retryable=True,
            details=details,
        )

    return _failure_result(
        model_name=model_name,
        error_code=(
            LinguisticAnalysisErrorCode
            .LINGUISTIC_API_FAILED
        ),
        message=message,
        user_message=(
            "The linguistic candidates could not be "
            "generated."
        ),
        retryable=False,
        details=details,
    )


def _select_unique_candidates(
    candidates: list[LinguisticCandidate],
    maximum_candidates: int,
) -> list:
    """
    Remove duplicate candidate IDs and duplicate evidence.

    Candidates with the same evidence type, segment ID, and
    normalized transcript quotation represent the same
    observation.
    """

    selected_candidates: list[
        LinguisticCandidate
    ] = []

    seen_candidate_ids: set[str] = set()

    seen_observations: set[
        tuple[str, str, str]
    ] = set()

    for candidate in candidates:
        normalized_quotation = " ".join(
            candidate.transcript_text
            .lower()
            .split()
        )

        observation_key = (
            candidate.evidence_type,
            candidate.segment_id,
            normalized_quotation,
        )

        if (
            candidate.candidate_id
            in seen_candidate_ids
        ):
            logger.warning(
                "Ignoring duplicate Gemini candidate ID: %s",
                candidate.candidate_id,
            )
            continue

        if observation_key in seen_observations:
            logger.info(
                "Ignoring duplicate linguistic candidate: %s",
                candidate.candidate_id,
            )
            continue

        seen_candidate_ids.add(
            candidate.candidate_id
        )

        seen_observations.add(
            observation_key
        )

        selected_candidates.append(
            candidate
        )

        if (
            len(selected_candidates)
            >= maximum_candidates
        ):
            break

    return selected_candidates


def _validate_candidate_references(
    *,
    candidates: list[LinguisticCandidate],
    request: LinguisticCandidateRequest,
) -> tuple[
    list[LinguisticCandidate],
    list[str],
]:
    """
    Perform lightweight deterministic validation.

    Full transcript verification remains the responsibility
    of the spaCy Evidence Verification Tool.
    """

    segment_text_by_id = {
        segment.segment_id: segment.text
        for segment in request.segments
    }

    valid_candidates: list[
        LinguisticCandidate
    ] = []

    warnings: list[str] = []

    for candidate in candidates:
        segment_text = segment_text_by_id.get(
            candidate.segment_id
        )

        if segment_text is None:
            warnings.append(
                "Candidate "
                f"'{candidate.candidate_id}' referenced "
                "an unknown segment and was removed."
            )
            continue

        if (
            candidate.transcript_text
            not in segment_text
        ):
            warnings.append(
                "Candidate "
                f"'{candidate.candidate_id}' did not quote "
                "the identified segment exactly and was "
                "removed."
            )
            continue

        valid_candidates.append(
            candidate
        )

    return (
        valid_candidates,
        warnings,
    )


def extract_linguistic_candidates(
    request: LinguisticCandidateRequest,
) -> LinguisticCandidateResult:
    """
    Extract linguistic candidates using Gemini.

    Gemini proposes candidates only. This tool performs
    lightweight checks, while spaCy performs the complete
    transcript and structure verification.
    """

    logger.info(
        "Gemini Linguistic Candidate Tool started"
    )

    settings = get_settings()

    model_name = (
        settings.gemini_linguistic_model
    )

    try:
        validated_request = (
            LinguisticCandidateRequest
            .model_validate(request)
        )

    except ValidationError as exc:
        return _failure_result(
            model_name=model_name,
            error_code=(
                LinguisticAnalysisErrorCode
                .INVALID_REQUEST
            ),
            message=(
                "The candidate-extraction request failed "
                f"Pydantic validation: {exc}"
            ),
            user_message=(
                "The linguistic-analysis request is invalid."
            ),
            retryable=False,
        )

    try:
        prompt = build_linguistic_candidate_prompt(
            request_id=(
                validated_request.request_id
            ),
            segments=validated_request.segments,
            content_context=(
                validated_request.content_context
            ),
            maximum_candidates=(
                validated_request
                .maximum_candidates
            ),
        )

    except ValueError as exc:
        return _failure_result(
            model_name=model_name,
            error_code=(
                LinguisticAnalysisErrorCode
                .INVALID_REQUEST
            ),
            message=(
                "The linguistic candidate prompt could "
                f"not be created: {exc}"
            ),
            user_message=(
                "The linguistic-analysis request could not "
                "be prepared."
            ),
            retryable=False,
        )

    try:
        client = _create_gemini_client()

    except ValueError as exc:
        return _failure_result(
            model_name=model_name,
            error_code=(
                LinguisticAnalysisErrorCode
                .GEMINI_API_KEY_MISSING
            ),
            message=str(exc),
            user_message=(
                "The Gemini API key is not configured."
            ),
            retryable=False,
        )

    except Exception as exc:
        return _failure_result(
            model_name=model_name,
            error_code=(
                LinguisticAnalysisErrorCode
                .LINGUISTIC_API_FAILED
            ),
            message=(
                "The Gemini client could not be created: "
                f"{_sanitize_exception_message(exc)}"
            ),
            user_message=(
                "The linguistic-analysis service could "
                "not be initialized."
            ),
            retryable=False,
        )

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=(
                    LINGUISTIC_CANDIDATE_SYSTEM_INSTRUCTION
                ),
                response_mime_type=(
                    "application/json"
                ),
                response_json_schema=(
                    GeminiCandidateResponse
                    .model_json_schema()
                ),
                temperature=0.1,
            ),
        )

    except Exception as exc:
        return _classify_gemini_error(
            exception=exc,
            model_name=model_name,
        )

    response_text = getattr(
        response,
        "text",
        None,
    )

    if not isinstance(
        response_text,
        str,
    ) or not response_text.strip():
        return _failure_result(
            model_name=model_name,
            error_code=(
                LinguisticAnalysisErrorCode
                .INVALID_LINGUISTIC_RESPONSE
            ),
            message=(
                "Gemini returned an empty linguistic "
                "candidate response."
            ),
            user_message=(
                "The linguistic-analysis service returned "
                "an invalid response."
            ),
            retryable=True,
        )

    try:
        parsed_response = (
            GeminiCandidateResponse
            .model_validate_json(
                response_text
            )
        )

    except ValidationError as exc:
        return _failure_result(
            model_name=model_name,
            error_code=(
                LinguisticAnalysisErrorCode
                .LINGUISTIC_RESPONSE_PARSING_FAILED
            ),
            message=(
                "Gemini returned a linguistic response "
                f"that failed schema validation: {exc}"
            ),
            user_message=(
                "The linguistic-analysis response could "
                "not be validated."
            ),
            retryable=True,
            details={
                "exception_type": (
                    type(exc).__name__
                ),
                "response_preview": (
                    response_text[:500]
                ),
            },
        )

    unique_candidates = (
        _select_unique_candidates(
            candidates=(
                parsed_response.candidates
            ),
            maximum_candidates=(
                validated_request
                .maximum_candidates
            ),
        )
    )

    (
        valid_candidates,
        reference_warnings,
    ) = _validate_candidate_references(
        candidates=unique_candidates,
        request=validated_request,
    )

    warnings = list(
        dict.fromkeys(
            [
                *parsed_response.warnings,
                *reference_warnings,
            ]
        )
    )

    if (
        parsed_response.candidates
        and not valid_candidates
    ):
        warnings.append(
            "Gemini proposed candidates, but none passed "
            "the initial transcript-reference checks."
        )

    result = LinguisticCandidateResult(
        status="success",
        provider="gemini",
        model_name=model_name,
        candidates=valid_candidates,
        detected_content_context=(
            parsed_response
            .detected_content_context
        ),
        context_explanation=(
            parsed_response
            .context_explanation
        ),
        warnings=warnings,
    )

    logger.info(
        "Gemini Linguistic Candidate Tool completed "
        "with %s accepted candidate(s)",
        len(result.candidates),
    )

    return result
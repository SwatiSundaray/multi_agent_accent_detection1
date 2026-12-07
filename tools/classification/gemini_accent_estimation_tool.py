import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import ValidationError

from config.settings import get_settings
from models.accent_classification_models import (
    AccentEvidenceReference,
    GeminiAccentEstimate,
    GeminiAccentEstimationRequest,
    GeminiAccentEstimationResult,
)
from models.error_models import (
    AccentClassificationErrorCode,
    create_accent_classification_error,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = (
    "gemini_accent_estimation_tool"
)

DEFAULT_MODEL_NAME = "gemini-2.5-flash"

AUDIO_MIME_TYPE = "audio/wav"

REMOTE_FILE_READY_STATES = {
    "ACTIVE",
    "READY",
    "SUCCEEDED",
}

REMOTE_FILE_FAILED_STATES = {
    "FAILED",
    "ERROR",
    "CANCELLED",
}

REMOTE_FILE_POLL_INTERVAL_SECONDS = 1.0

REMOTE_FILE_PROCESSING_TIMEOUT_SECONDS = 60.0


def _normalize_messages(
    messages: list[str],
) -> list[str]:
    """Normalize and deduplicate diagnostic messages."""

    return list(
        dict.fromkeys(
            message.strip()
            for message in messages
            if (
                isinstance(
                    message,
                    str,
                )
                and message.strip()
            )
        )
    )


def _get_setting(
    *names: str,
    default: Any = None,
) -> Any:
    """
    Read the first available non-empty setting.

    Environment variables are checked first. Pydantic settings
    attributes are used as a fallback.
    """

    for name in names:
        environment_value = os.getenv(
            name
        )

        if (
            isinstance(
                environment_value,
                str,
            )
            and environment_value.strip()
        ):
            return environment_value.strip()

    try:
        settings = get_settings()

    except Exception:
        logger.exception(
            "Application settings could not be loaded"
        )

        return default

    for name in names:
        attribute_name = (
            name.lower()
        )

        value = getattr(
            settings,
            attribute_name,
            None,
        )

        if value is not None:
            if (
                isinstance(
                    value,
                    str,
                )
                and not value.strip()
            ):
                continue

            return value

    return default


def _resolve_api_key() -> str | None:
    """Resolve the Gemini API key."""

    value = _get_setting(
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        default=None,
    )

    if not isinstance(
        value,
        str,
    ):
        return None

    normalized_value = value.strip()

    return (
        normalized_value
        if normalized_value
        else None
    )


def _resolve_model_name() -> str:
    """Resolve the configured Agent 5 Gemini model."""

    value = _get_setting(
        "ACCENT_CLASSIFICATION_MODEL_NAME",
        "GEMINI_ACCENT_MODEL_NAME",
        "GEMINI_MODEL_NAME",
        default=DEFAULT_MODEL_NAME,
    )

    if (
        not isinstance(
            value,
            str,
        )
        or not value.strip()
    ):
        return DEFAULT_MODEL_NAME

    return value.strip()


def _build_failure_result(
    *,
    model_name: str,
    attempt_number: int,
    error_code: AccentClassificationErrorCode,
    message: str,
    user_message: str,
    retryable: bool,
    details: dict[str, Any] | None = None,
    limitations: list[str] | None = None,
) -> GeminiAccentEstimationResult:
    """Build a controlled Gemini estimation failure."""

    error = create_accent_classification_error(
        component=COMPONENT_NAME,
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=retryable,
        details=details,
    )

    return GeminiAccentEstimationResult(
        status=(
            "retryable_failure"
            if retryable
            else "terminal_failure"
        ),
        model_name=model_name,
        attempt_number=attempt_number,
        estimate=None,
        warnings=[],
        limitations=_normalize_messages(
            limitations
            or []
        ),
        error=error,
    )


def _classify_api_exception(
    exception: Exception,
) -> tuple[
    AccentClassificationErrorCode,
    bool,
]:
    """
    Map an SDK exception to a controlled error code.

    The SDK may expose different exception classes across
    versions, so classification uses the exception type and
    normalized message without depending on private SDK APIs.
    """

    exception_name = (
        type(exception).__name__.lower()
    )

    message = str(
        exception
    ).lower()

    combined_text = (
        f"{exception_name} {message}"
    )

    if any(
        marker in combined_text
        for marker in (
            "api key",
            "api_key",
            "unauthenticated",
            "authentication",
            "401",
        )
    ):
        return (
            AccentClassificationErrorCode
            .AUTHENTICATION_FAILED,
            False,
        )

    if any(
        marker in combined_text
        for marker in (
            "permission",
            "forbidden",
            "403",
        )
    ):
        return (
            AccentClassificationErrorCode
            .PERMISSION_DENIED,
            False,
        )

    if any(
        marker in combined_text
        for marker in (
            "rate limit",
            "resource_exhausted",
            "resource exhausted",
            "429",
            "quota",
        )
    ):
        return (
            AccentClassificationErrorCode
            .ACCENT_ESTIMATION_RATE_LIMITED,
            True,
        )

    if any(
        marker in combined_text
        for marker in (
            "timeout",
            "deadline",
            "timed out",
            "deadline_exceeded",
        )
    ):
        return (
            AccentClassificationErrorCode
            .ACCENT_ESTIMATION_TIMEOUT,
            True,
        )

    if any(
        marker in combined_text
        for marker in (
            "not found",
            "model unavailable",
            "unsupported model",
            "404",
        )
    ):
        return (
            AccentClassificationErrorCode
            .ACCENT_MODEL_UNAVAILABLE,
            False,
        )

    return (
        AccentClassificationErrorCode
        .ACCENT_ESTIMATION_API_FAILED,
        True,
    )


def _get_remote_file_state(
    remote_file: Any,
) -> str:
    """Normalize an uploaded-file processing state."""

    state = getattr(
        remote_file,
        "state",
        None,
    )

    if state is None:
        return "UNKNOWN"

    state_name = getattr(
        state,
        "name",
        state,
    )

    return str(
        state_name
    ).strip().upper()


def _wait_for_remote_file(
    *,
    client: genai.Client,
    remote_file: Any,
) -> Any:
    """Wait until the uploaded audio is available to Gemini."""

    remote_file_name = getattr(
        remote_file,
        "name",
        None,
    )

    if not remote_file_name:
        return remote_file

    deadline = (
        time.monotonic()
        + REMOTE_FILE_PROCESSING_TIMEOUT_SECONDS
    )

    current_file = remote_file

    while True:
        state = _get_remote_file_state(
            current_file
        )

        if state in REMOTE_FILE_READY_STATES:
            return current_file

        if state in REMOTE_FILE_FAILED_STATES:
            raise RuntimeError(
                "The uploaded selected-speech audio "
                f"entered remote state {state}."
            )

        if state in {
            "UNKNOWN",
            "UNSPECIFIED",
            "STATE_UNSPECIFIED",
        }:
            return current_file

        if time.monotonic() >= deadline:
            raise TimeoutError(
                "The uploaded selected-speech audio did "
                "not become available within "
                f"{REMOTE_FILE_PROCESSING_TIMEOUT_SECONDS:.0f} "
                "seconds."
            )

        time.sleep(
            REMOTE_FILE_POLL_INTERVAL_SECONDS
        )

        current_file = client.files.get(
            name=remote_file_name
        )


def _delete_remote_file(
    *,
    client: genai.Client,
    remote_file: Any,
) -> str | None:
    """
    Delete an uploaded Gemini file.

    Cleanup failure is returned as a warning because it must not
    discard an otherwise valid accent estimate.
    """

    remote_file_name = getattr(
        remote_file,
        "name",
        None,
    )

    if not remote_file_name:
        return None

    try:
        client.files.delete(
            name=remote_file_name
        )

    except Exception as exc:
        logger.warning(
            "Gemini remote audio cleanup failed: %s",
            exc,
        )

        return (
            "The temporary Gemini audio upload could not "
            "be deleted automatically."
        )

    return None


def _format_evidence_inventory(
    evidence: list[
        AccentEvidenceReference
    ],
) -> str:
    """Serialize concise evidence context for the prompt."""

    evidence_payload = [
        {
            "evidence_id": item.evidence_id,
            "source": item.source,
            "evidence_type": (
                item.evidence_type
            ),
            "summary": item.summary,
            "reliability": (
                item.reliability
            ),
            "segment_ids": list(
                item.segment_ids
            ),
            "limitations": list(
                item.limitations
            ),
        }
        for item in evidence
    ]

    return json.dumps(
        evidence_payload,
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
    )


def _build_prompt(
    request: GeminiAccentEstimationRequest,
) -> str:
    """
    Build the constrained accent-estimation prompt.

    Gemini proposes hypotheses and evidence links. It does not
    make the final Agent 5 decision or calculate the top-two
    margin.
    """

    allowed_labels = ", ".join(
        request.allowed_accent_labels
    )

    evidence_inventory = (
        _format_evidence_inventory(
            request.available_evidence
        )
    )

    correction_section = ""

    if request.correction_feedback:
        correction_lines = "\n".join(
            f"- {message}"
            for message
            in request.correction_feedback
        )

        correction_section = (
            "\n\nThis is correction attempt "
            f"{request.attempt_number}. Correct every "
            "issue below without inventing evidence:\n"
            f"{correction_lines}"
        )

    return (
        "You are analyzing speech pronunciation and prosody, "
        "not inferring nationality, ethnicity, birthplace, "
        "citizenship, or identity.\n\n"
        "Estimate which allowed English-accent categories the "
        "speech most closely resembles. Treat labels only as "
        "speech-pattern categories.\n\n"
        "Allowed labels:\n"
        f"{allowed_labels}\n\n"
        "Rules:\n"
        "1. Listen to the attached WAV audio as the primary "
        "acoustic evidence.\n"
        "2. Use linguistic evidence only as secondary support.\n"
        "3. Weak vocabulary evidence must not override clear "
        "pronunciation and prosodic evidence.\n"
        "4. Return between 2 and 4 distinct hypotheses when "
        "possible.\n"
        "5. Use only labels from the allowed-label list.\n"
        "6. support_score is relative model support from 0 to 1; "
        "it is not a calibrated probability.\n"
        "7. Scores do not need to sum to 1.\n"
        "8. Use 'uncertain' when the audio does not support a "
        "stable category and 'other' when speech is clear but "
        "does not fit the named categories.\n"
        "9. Cite only evidence IDs present in the supplied "
        "inventory.\n"
        "10. Do not place one evidence ID in both supporting and "
        "conflicting lists for the same hypothesis.\n"
        "11. Keep observations specific to audible or supplied "
        "linguistic features.\n"
        "12. Do not calculate a final confidence band, final "
        "classification status, or top-two margin. Python will "
        "calculate the final decision deterministically.\n\n"
        "Evidence-quality metadata:\n"
        f"- Usable source speech: "
        f"{request.usable_speech_seconds:.3f} seconds\n"
        f"- Audio-quality score: "
        f"{request.audio_quality_score:.3f}\n"
        f"- Acoustic reliability: "
        f"{request.acoustic_reliability:.3f}\n"
        f"- Linguistic reliability: "
        f"{request.linguistic_reliability!r}\n"
        f"- Transcription quality: "
        f"{request.transcription_quality_score!r}\n\n"
        "Available evidence inventory:\n"
        f"{evidence_inventory}\n\n"
        "Return a concise evidence-linked explanation and state "
        "limitations explicitly."
        f"{correction_section}"
    )


def _extract_estimate(
    response: Any,
) -> GeminiAccentEstimate:
    """Extract and validate the structured Gemini response."""

    parsed_response = getattr(
        response,
        "parsed",
        None,
    )

    if isinstance(
        parsed_response,
        GeminiAccentEstimate,
    ):
        return parsed_response

    if parsed_response is not None:
        return (
            GeminiAccentEstimate
            .model_validate(
                parsed_response
            )
        )

    response_text = getattr(
        response,
        "text",
        None,
    )

    if (
        not isinstance(
            response_text,
            str,
        )
        or not response_text.strip()
    ):
        raise ValueError(
            "Gemini returned no structured response text."
        )

    return (
        GeminiAccentEstimate
        .model_validate_json(
            response_text
        )
    )


def estimate_accent_with_gemini(
    request: GeminiAccentEstimationRequest,
) -> GeminiAccentEstimationResult:
    """
    Generate structured accent hypotheses from selected audio.

    This tool:

    - validates its structured request,
    - uploads selected_speech.wav,
    - sends audio and evidence context to Gemini,
    - requests Pydantic-compatible JSON output,
    - validates the structured estimate,
    - removes the temporary Gemini upload,
    - returns controlled API or parsing failures.

    The tool does not:

    - calculate the top-two margin,
    - assign the final Agent 5 status,
    - claim calibrated probabilities,
    - invent evidence IDs,
    - infer demographic identity.
    """

    logger.info(
        "Gemini Accent Estimation Tool started"
    )

    model_name = _resolve_model_name()

    try:
        validated_request = (
            GeminiAccentEstimationRequest
            .model_validate(
                request
            )
        )

    except ValidationError as exc:
        return _build_failure_result(
            model_name=model_name,
            attempt_number=1,
            error_code=(
                AccentClassificationErrorCode
                .INVALID_REQUEST
            ),
            message=(
                "The Gemini accent-estimation request "
                f"failed Pydantic validation: {exc}"
            ),
            user_message=(
                "The accent-estimation request is invalid."
            ),
            retryable=False,
            details={
                "validation_error": str(
                    exc
                ),
            },
        )

    attempt_number = (
        validated_request.attempt_number
    )

    selected_audio_path = (
        validated_request
        .selected_audio_path
    )

    if not selected_audio_path.exists():
        return _build_failure_result(
            model_name=model_name,
            attempt_number=attempt_number,
            error_code=(
                AccentClassificationErrorCode
                .SELECTED_AUDIO_NOT_FOUND
            ),
            message=(
                "The selected-speech WAV does not exist: "
                f"{selected_audio_path}"
            ),
            user_message=(
                "The selected speech audio could not be "
                "found."
            ),
            retryable=False,
            details={
                "selected_audio_path": str(
                    selected_audio_path
                ),
            },
        )

    if not selected_audio_path.is_file():
        return _build_failure_result(
            model_name=model_name,
            attempt_number=attempt_number,
            error_code=(
                AccentClassificationErrorCode
                .SELECTED_AUDIO_PATH_INVALID
            ),
            message=(
                "The selected-speech path is not a file: "
                f"{selected_audio_path}"
            ),
            user_message=(
                "The selected speech audio path is invalid."
            ),
            retryable=False,
            details={
                "selected_audio_path": str(
                    selected_audio_path
                ),
            },
        )

    api_key = _resolve_api_key()

    if api_key is None:
        return _build_failure_result(
            model_name=model_name,
            attempt_number=attempt_number,
            error_code=(
                AccentClassificationErrorCode
                .GEMINI_API_KEY_MISSING
            ),
            message=(
                "No Gemini API key was configured for "
                "Agent 5."
            ),
            user_message=(
                "The accent-estimation service is not "
                "configured."
            ),
            retryable=False,
        )

    try:
        client = genai.Client(
            api_key=api_key
        )

    except Exception as exc:
        error_code, retryable = (
            _classify_api_exception(
                exc
            )
        )

        return _build_failure_result(
            model_name=model_name,
            attempt_number=attempt_number,
            error_code=error_code,
            message=(
                "The Gemini client could not be created: "
                f"{exc}"
            ),
            user_message=(
                "The accent-estimation service could not "
                "be initialized."
            ),
            retryable=retryable,
            details={
                "exception_type": (
                    type(exc).__name__
                ),
            },
        )

    remote_file: Any | None = None
    cleanup_warning: str | None = None

    try:
        remote_file = client.files.upload(
            file=str(
                selected_audio_path
            ),
            config=types.UploadFileConfig(
                mime_type=AUDIO_MIME_TYPE,
                display_name=(
                    f"agent5_{validated_request.request_id}"
                ),
            ),
        )

        remote_file = _wait_for_remote_file(
            client=client,
            remote_file=remote_file,
        )

        remote_uri = getattr(
            remote_file,
            "uri",
            None,
        )

        remote_mime_type = getattr(
            remote_file,
            "mime_type",
            None,
        ) or AUDIO_MIME_TYPE

        if (
            not isinstance(
                remote_uri,
                str,
            )
            or not remote_uri.strip()
        ):
            return _build_failure_result(
                model_name=model_name,
                attempt_number=attempt_number,
                error_code=(
                    AccentClassificationErrorCode
                    .REMOTE_FILE_INVALID
                ),
                message=(
                    "Gemini uploaded the selected audio "
                    "without returning a valid file URI."
                ),
                user_message=(
                    "The selected speech audio could not "
                    "be prepared for accent estimation."
                ),
                retryable=True,
                details={
                    "selected_audio_path": str(
                        selected_audio_path
                    ),
                },
            )

        prompt = _build_prompt(
            validated_request
        )

        response = (
            client.models.generate_content(
                model=model_name,
                contents=[
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_uri(
                                file_uri=remote_uri,
                                mime_type=(
                                    remote_mime_type
                                ),
                            ),
                            types.Part.from_text(
                                text=prompt
                            ),
                        ],
                    )
                ],
                config=(
                    types.GenerateContentConfig(
                        temperature=0.1,
                        response_mime_type=(
                            "application/json"
                        ),
                        response_json_schema=(
                            GeminiAccentEstimate
                            .model_json_schema()
                        ),
                    )
                ),
            )
        )

        try:
            estimate = _extract_estimate(
                response
            )

        except (
            ValidationError,
            ValueError,
            TypeError,
            json.JSONDecodeError,
        ) as exc:
            return _build_failure_result(
                model_name=model_name,
                attempt_number=attempt_number,
                error_code=(
                    AccentClassificationErrorCode
                    .ACCENT_ESTIMATION_PARSING_FAILED
                ),
                message=(
                    "Gemini returned an invalid structured "
                    f"accent estimate: {exc}"
                ),
                user_message=(
                    "The accent estimate could not be "
                    "validated."
                ),
                retryable=True,
                details={
                    "exception_type": (
                        type(exc).__name__
                    ),
                    "response_text": (
                        str(
                            getattr(
                                response,
                                "text",
                                "",
                            )
                        )[:2000]
                    ),
                },
            )

        allowed_labels = set(
            validated_request
            .allowed_accent_labels
        )

        unsupported_labels = sorted(
            {
                hypothesis.accent
                for hypothesis
                in estimate.hypotheses
                if hypothesis.accent
                not in allowed_labels
            }
        )

        if unsupported_labels:
            return _build_failure_result(
                model_name=model_name,
                attempt_number=attempt_number,
                error_code=(
                    AccentClassificationErrorCode
                    .UNSUPPORTED_ACCENT_LABEL
                ),
                message=(
                    "Gemini returned unsupported accent "
                    f"labels: {unsupported_labels}"
                ),
                user_message=(
                    "The accent estimate contained "
                    "unsupported categories."
                ),
                retryable=True,
                details={
                    "unsupported_labels": (
                        unsupported_labels
                    ),
                    "allowed_labels": sorted(
                        allowed_labels
                    ),
                },
            )

        logger.info(
            "Gemini Accent Estimation Tool completed: "
            "request_id=%s, model=%s, attempt=%s, "
            "hypotheses=%s",
            validated_request.request_id,
            model_name,
            attempt_number,
            len(
                estimate.hypotheses
            ),
        )

        return GeminiAccentEstimationResult(
            status="success",
            model_name=model_name,
            attempt_number=attempt_number,
            estimate=estimate,
            warnings=[],
            limitations=_normalize_messages(
                estimate.limitations
            ),
            error=None,
        )

    except TimeoutError as exc:
        return _build_failure_result(
            model_name=model_name,
            attempt_number=attempt_number,
            error_code=(
                AccentClassificationErrorCode
                .ACCENT_ESTIMATION_TIMEOUT
            ),
            message=str(
                exc
            ),
            user_message=(
                "The accent-estimation request timed out."
            ),
            retryable=True,
            details={
                "exception_type": (
                    type(exc).__name__
                ),
            },
        )

    except Exception as exc:
        error_code, retryable = (
            _classify_api_exception(
                exc
            )
        )

        logger.exception(
            "Gemini accent estimation failed"
        )

        return _build_failure_result(
            model_name=model_name,
            attempt_number=attempt_number,
            error_code=error_code,
            message=(
                "Gemini accent estimation failed: "
                f"{exc}"
            ),
            user_message=(
                "The accent-estimation service could not "
                "complete the request."
            ),
            retryable=retryable,
            details={
                "exception_type": (
                    type(exc).__name__
                ),
                "selected_audio_path": str(
                    selected_audio_path
                ),
            },
        )

    finally:
        if remote_file is not None:
            cleanup_warning = (
                _delete_remote_file(
                    client=client,
                    remote_file=remote_file,
                )
            )

            if cleanup_warning:
                logger.warning(
                    cleanup_warning
                )
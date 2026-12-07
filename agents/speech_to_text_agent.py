import logging
from pathlib import Path
from typing import Callable, TypeVar

from pydantic import ValidationError

from config.settings import get_settings
from models.error_models import (
    TranscriptionError,
    TranscriptionErrorCode,
    create_transcription_error,
)
from models.transcription_models import (
    SpeechRecognitionRequest,
    SpeechRecognitionResult,
    SpeechToTextRequest,
    TranscriptQualityRequest,
    TranscriptQualityResult,
    TranscriptSegment,
    TranscriptionResult,
)
from tools.transcription.gemini_speech_recognition_tool import (
    recognize_speech,
)
from tools.transcription.transcript_quality_tool import (
    validate_transcript_quality,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = "speech_to_text_agent"

ToolResultType = TypeVar("ToolResultType")


def _create_failure_result(
    *,
    request_id: str,
    model_name: str,
    error: TranscriptionError,
) -> TranscriptionResult:
    """Create the final failed Agent 2 result."""

    status = (
        "retryable_failure"
        if error.retryable
        else "terminal_failure"
    )
    
    return TranscriptionResult(
        status=status,
        request_id=request_id,
        provider="gemini",
        model_name=model_name,
        error=error,
    )


def _create_unexpected_failure(
    *,
    request_id: str,
    model_name: str,
    message: str,
) -> TranscriptionResult:
    """Create a controlled unexpected Agent 2 failure."""

    error = create_transcription_error(
        component=COMPONENT_NAME,
        error_code=(
            TranscriptionErrorCode
            .UNEXPECTED_TRANSCRIPTION_ERROR
        ),
        message=message,
        user_message=(
            "The audio could not be transcribed because "
            "of an unexpected error."
        ),
        retryable=False,
    )

    return _create_failure_result(
        request_id=request_id,
        model_name=model_name,
        error=error,
    )


def _run_with_retries(
    *,
    operation_name: str,
    operation: Callable[[], ToolResultType],
    maximum_attempts: int,
) -> ToolResultType:
    """
    Run a tool operation with controlled retries.

    The tool result must provide:
    - status
    - error for failed results
    """

    last_result: ToolResultType | None = None

    for attempt in range(
        1,
        maximum_attempts + 1,
    ):
        logger.info(
            "%s attempt %s of %s",
            operation_name,
            attempt,
            maximum_attempts,
        )

        result = operation()
        last_result = result

        status = getattr(
            result,
            "status",
            None,
        )

        if status == "success":
            return result

        error = getattr(
            result,
            "error",
            None,
        )

        retryable = bool(
            error is not None
            and error.retryable
        )

        if not retryable:
            return result

        if attempt >= maximum_attempts:
            logger.warning(
                "%s reached its retry limit",
                operation_name,
            )

            return result

        logger.warning(
            "%s failed temporarily and will be retried",
            operation_name,
        )

    if last_result is None:
        raise RuntimeError(
            f"{operation_name} produced no result."
        )

    return last_result


def _convert_segments(
    recognition_result: SpeechRecognitionResult,
) -> list[TranscriptSegment]:
    """Convert raw Gemini segments into Agent 2 segments."""

    return [
        TranscriptSegment(
            segment_id=segment.segment_id,
            start_seconds=(
                segment.start_seconds
            ),
            end_seconds=(
                segment.end_seconds
            ),
            text=segment.text,
            language_code=(
                segment.language_code
            ),
            speaker_label=(
                segment.speaker_label
            ),
            confidence=segment.confidence,
            words=segment.words,
        )
        for segment in recognition_result.segments
    ]


def _merge_unique_messages(
    *message_groups: list[str],
) -> list[str]:
    """Combine message lists without duplicate entries."""

    return list(
        dict.fromkeys(
            message
            for group in message_groups
            for message in group
            if message.strip()
        )
    )


def _create_controlled_outcome(
    *,
    status: str,
    request_id: str,
    recognition_result: SpeechRecognitionResult,
    quality_result: TranscriptQualityResult,
    additional_warnings: list[str] | None = None,
    additional_limitations: list[str] | None = None,
) -> TranscriptionResult:
    """Create a non-error Agent 2 analysis outcome."""

    warnings = _merge_unique_messages(
        recognition_result.warnings,
        quality_result.warnings,
        additional_warnings or [],
    )

    limitations = _merge_unique_messages(
        quality_result.limitations,
        additional_limitations or [],
    )
    logger.info(
    "Transcript type before final result: %s",
    type(recognition_result.transcript).__name__,)
    return TranscriptionResult(
        status=status,
        request_id=request_id,
        provider="gemini",
        model_name=recognition_result.model_name,
        language_code=(
            recognition_result.primary_language
        ),
        language_confidence=(
            recognition_result
            .primary_language_confidence
        ),
        english_probability=(
            recognition_result.english_probability
        ),

        # Must be a string, not a tuple.
        transcript=recognition_result.transcript,

        segments=_convert_segments(
            recognition_result
        ),
        usable_speech_seconds=(
            quality_result.usable_speech_seconds
        ),
        quality_score=(
            quality_result.quality_score
        ),
        code_switching_detected=(
            quality_result.code_switching_detected
        ),
        english_segment_ids=list(
            quality_result.english_segment_ids
        ),
        excluded_segment_ids=list(
            quality_result.excluded_segment_ids
        ),
        warnings=warnings,
        limitations=limitations,
        error=None,
    )


def _determine_final_status(
    *,
    quality_result: TranscriptQualityResult,
    expected_language: str,
) -> str:
    """Determine the Agent 2 status from quality results."""

    if quality_result.status == "invalid":
        return "insufficient_evidence"

    if quality_result.status == "unusable":
        if (
            quality_result
            .usable_speech_seconds
            > 0
            and not quality_result
            .english_segment_ids
        ):
            return "non_english"

        if (
            quality_result
            .english_speech_ratio
            is not None
            and quality_result
            .english_speech_ratio
            < get_settings()
            .minimum_english_ratio_threshold
        ):
            return "non_english"

        return "insufficient_evidence"

    if quality_result.status == "limited":
        return "limited"

    if quality_result.status == "valid":
        return "success"

    logger.error(
        "Unsupported transcript quality status: %r",
        quality_result.status,
    )

    return "insufficient_evidence"


def run_speech_to_text_agent(
    request: SpeechToTextRequest,
) -> TranscriptionResult:
    """
    Run the complete Speech-to-Text Agent.

    Processing order:
    1. Validate Agent 2 input.
    2. Call Gemini Speech Recognition Tool.
    3. Retry temporary Gemini failures once.
    4. Validate transcript quality deterministically.
    5. Select English transcript segments.
    6. Return a structured transcription result.
    """

    logger.info(
        "Speech-to-Text Agent started"
    )

    settings = get_settings()
    model_name = (
        settings.gemini_transcription_model
    )

    try:
        validated_request = (
            SpeechToTextRequest.model_validate(
                request
            )
        )

    except ValidationError as exc:
        request_id = getattr(
            request,
            "request_id",
            "unknown_request",
        )

        error = create_transcription_error(
            component=COMPONENT_NAME,
            error_code=(
                TranscriptionErrorCode
                .INVALID_REQUEST
            ),
            message=(
                "The Speech-to-Text Agent request failed "
                f"Pydantic validation: {exc}"
            ),
            user_message=(
                "The speech-to-text request is invalid."
            ),
            retryable=False,
        )

        return _create_failure_result(
            request_id=request_id,
            model_name=model_name,
            error=error,
        )

    request_id = validated_request.request_id

    try:
        recognition_result = _run_with_retries(
            operation_name=(
                "gemini_speech_recognition"
            ),
            maximum_attempts=(
                settings
                .maximum_transcription_attempts
            ),
            operation=lambda: recognize_speech(
                SpeechRecognitionRequest(
                    request_id=request_id,
                    audio_path=(
                        validated_request.audio_path
                    ),
                    audio_duration_seconds=(
                        validated_request
                        .audio_duration_seconds
                    ),
                    expected_language=(
                        validated_request
                        .expected_language
                    ),
                    include_word_timestamps=True,
                    enable_speaker_diarization=False,
                    preserve_code_switching=True,
                    custom_vocabulary=[],
                )
            ),
        )

        if recognition_result.status != "success":
            if recognition_result.error is None:
                return _create_unexpected_failure(
                    request_id=request_id,
                    model_name=model_name,
                    message=(
                        "Gemini Speech Recognition returned "
                        "a failed status without an error."
                    ),
                )

            return _create_failure_result(
                request_id=request_id,
                model_name=model_name,
                error=recognition_result.error,
            )

        quality_result = (
            validate_transcript_quality(
                TranscriptQualityRequest(
                    audio_duration_seconds=(
                        validated_request
                        .audio_duration_seconds
                    ),
                    expected_language=(
                        validated_request
                        .expected_language
                    ),
                    primary_language=(
                        recognition_result
                        .primary_language
                    ),
                    transcript=(
                        recognition_result
                        .transcript
                    ),
                    segments=(
                        recognition_result.segments
                    ),
                    provider_code_switching_detected=(
                        recognition_result
                        .code_switching_detected
                    ),
                    minimum_usable_speech_seconds=(
                        settings
                        .minimum_usable_speech_seconds
                    ),
                    normal_english_ratio_threshold=(
                        settings
                        .normal_english_ratio_threshold
                    ),
                    minimum_english_ratio_threshold=(
                        settings
                        .minimum_english_ratio_threshold
                    ),
                    maximum_repeated_segment_ratio=(
                        settings
                        .maximum_repeated_segment_ratio
                    ),
                )
            )
        )

        final_status = _determine_final_status(
            quality_result=quality_result,
            expected_language=(
                validated_request.expected_language
            ),
        )

        if final_status == "non_english":
            result = _create_controlled_outcome(
                status="non_english",
                request_id=request_id,
                recognition_result=(
                    recognition_result
                ),
                quality_result=quality_result,
                additional_warnings=[
                    (
                        "The audio is primarily "
                        "non-English."
                    ),
                ],
                additional_limitations=[
                    (
                        "Accent analysis supports "
                        "English-language speech only."
                    ),
                ],
            )

        elif (
            final_status
            == "insufficient_evidence"
        ):
            result = _create_controlled_outcome(
                status="insufficient_evidence",
                request_id=request_id,
                recognition_result=(
                    recognition_result
                ),
                quality_result=quality_result,
                additional_warnings=[
                    (
                        "The transcript does not contain "
                        "enough reliable English speech."
                    ),
                ],
            )

        elif final_status == "limited":
            result = _create_controlled_outcome(
                status="limited",
                request_id=request_id,
                recognition_result=(
                    recognition_result
                ),
                quality_result=quality_result,
            )

        else:
            result = _create_controlled_outcome(
                status="success",
                request_id=request_id,
                recognition_result=(
                    recognition_result
                ),
                quality_result=quality_result,
            )

        logger.info(
            "Speech-to-Text Agent completed with "
            "status=%s, quality_score=%.4f",
            result.status,
            result.quality_score,
        )

        return result

    except ValidationError as exc:
        return _create_unexpected_failure(
            request_id=request_id,
            model_name=model_name,
            message=(
                "Agent 2 produced an invalid structured "
                f"result: {exc}"
            ),
        )

    except Exception as exc:
        logger.exception(
            "Unexpected Speech-to-Text Agent failure"
        )

        return _create_unexpected_failure(
            request_id=request_id,
            model_name=model_name,
            message=(
                "Unexpected Speech-to-Text Agent "
                f"failure: {exc}"
            ),
        )
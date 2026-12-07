import logging
import re
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import ValidationError

from config.settings import get_settings
from models.error_models import (
    TranscriptionError,
    TranscriptionErrorCode,
    create_transcription_error,
)
from models.transcription_models import (
    RawTranscriptSegment,
    SpeechRecognitionRequest,
    SpeechRecognitionResult,
    TranscriptWord,
)
from services.temporary_file_service import (
    validate_temporary_path,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = "gemini_speech_recognition_tool"
#MODEL_NAME = "gemini-3.5-transcribe"
RETRYABLE_STATUS_CODES = {
    408,
    429,
    500,
    502,
    503,
    504,
}


def _failure_result(
    *,
    model_name: str,
    error_code: TranscriptionErrorCode,
    message: str,
    user_message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> SpeechRecognitionResult:
    """Create a validated failed speech-recognition result."""

    status = (
        "retryable_failure"
        if retryable
        else "terminal_failure"
    )

    error = create_transcription_error(
        component=COMPONENT_NAME,
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=retryable,
        details=details,
    )

    return SpeechRecognitionResult(
        status=status,
        provider="gemini",
        model_name=model_name,
        error=error,
    )


def _validate_audio_file(
    audio_path: Path,
    model_name: str,
) -> SpeechRecognitionResult | None:
    """Validate normalized audio before uploading it."""

    if not audio_path.exists():
        return _failure_result(
            model_name=model_name,
            error_code=(
                TranscriptionErrorCode
                .AUDIO_FILE_NOT_FOUND
            ),
            message=(
                "The normalized audio file does not exist."
            ),
            user_message=(
                "The audio file required for transcription "
                "could not be found."
            ),
            retryable=False,
        )

    if not audio_path.is_file():
        return _failure_result(
            model_name=model_name,
            error_code=(
                TranscriptionErrorCode.INVALID_AUDIO_PATH
            ),
            message=(
                "The normalized audio path is not a file."
            ),
            user_message=(
                "The audio path provided for transcription "
                "is invalid."
            ),
            retryable=False,
        )

    if audio_path.suffix.lower() != ".wav":
        return _failure_result(
            model_name=model_name,
            error_code=(
                TranscriptionErrorCode
                .INVALID_AUDIO_FORMAT
            ),
            message=(
                "The Speech Recognition Tool requires a "
                "normalized WAV file."
            ),
            user_message=(
                "The audio file is not in the required "
                "WAV format."
            ),
            retryable=False,
        )

    try:
        file_size_bytes = audio_path.stat().st_size

    except OSError as exc:
        return _failure_result(
            model_name=model_name,
            error_code=(
                TranscriptionErrorCode.INVALID_AUDIO_PATH
            ),
            message=(
                "The normalized audio file could not be "
                f"inspected: {exc}"
            ),
            user_message=(
                "The audio file could not be prepared for "
                "transcription."
            ),
            retryable=False,
        )

    if file_size_bytes <= 0:
        return _failure_result(
            model_name=model_name,
            error_code=(
                TranscriptionErrorCode.AUDIO_FILE_EMPTY
            ),
            message=(
                "The normalized audio file is empty."
            ),
            user_message=(
                "The audio file contains no data."
            ),
            retryable=False,
        )

    return None


def _create_gemini_client() -> genai.Client:
    """Create the configured Gemini client."""

    settings = get_settings()

    return genai.Client(
        api_key=settings.get_gemini_api_key(),
        http_options=types.HttpOptions(
            api_version=settings.gemini_api_version,
            timeout=(
                settings.transcription_timeout_seconds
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
        r"(?:error code|status code|http)[^\d]*(\d{3})",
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
    """Return a limited SDK error message safe for logging."""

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
    operation: str,
) -> SpeechRecognitionResult:
    """Convert Gemini SDK failures into controlled errors."""

    status_code = _get_http_status_code(
        exception
    )

    error_message = _sanitize_exception_message(
        exception
    )

    normalized_message = error_message.lower()

    details: dict[str, Any] = {
        "operation": operation,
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
                TranscriptionErrorCode.INVALID_REQUEST
            ),
            message=error_message,
            user_message=(
                "Gemini rejected the transcription request."
            ),
            retryable=False,
            details=details,
        )

    if status_code == 401:
        return _failure_result(
            model_name=model_name,
            error_code=(
                TranscriptionErrorCode
                .AUTHENTICATION_FAILED
            ),
            message=error_message,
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
                TranscriptionErrorCode.PERMISSION_DENIED
            ),
            message=error_message,
            user_message=(
                "The configured Gemini project does not "
                "have permission to perform transcription."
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
                TranscriptionErrorCode
                .TRANSCRIPTION_MODEL_UNAVAILABLE
            ),
            message=error_message,
            user_message=(
                "The configured Gemini transcription model "
                "is unavailable."
            ),
            retryable=False,
            details=details,
        )

    if status_code == 429:
        return _failure_result(
            model_name=model_name,
            error_code=(
                TranscriptionErrorCode
                .TRANSCRIPTION_RATE_LIMITED
            ),
            message=error_message,
            user_message=(
                "Gemini temporarily rate-limited the "
                "transcription request. It can be retried."
            ),
            retryable=True,
            details=details,
        )

    if (
        status_code in RETRYABLE_STATUS_CODES
        or "timeout" in normalized_message
        or "timed out" in normalized_message
        or "connection reset" in normalized_message
        or "temporarily unavailable"
        in normalized_message
    ):
        error_code = (
            TranscriptionErrorCode
            .TRANSCRIPTION_TIMEOUT
            if (
                "timeout" in normalized_message
                or "timed out"
                in normalized_message
            )
            else TranscriptionErrorCode
            .TRANSCRIPTION_API_FAILED
        )

        return _failure_result(
            model_name=model_name,
            error_code=error_code,
            message=error_message,
            user_message=(
                "The Gemini transcription request failed "
                "temporarily and can be retried."
            ),
            retryable=True,
            details=details,
        )

    error_code = (
        TranscriptionErrorCode.AUDIO_UPLOAD_FAILED
        if operation == "audio_upload"
        else TranscriptionErrorCode
        .TRANSCRIPTION_API_FAILED
    )

    return _failure_result(
        model_name=model_name,
        error_code=error_code,
        message=error_message,
        user_message=(
            "The audio could not be transcribed."
        ),
        retryable=False,
        details=details,
    )


def _parse_offset_seconds(
    value: str | float | int,
) -> float:
    """
    Convert Gemini offset values to seconds.

    Supported examples:
    - "0.700s"
    - "850ms"
    - 1.25
    """

    if isinstance(value, (int, float)):
        return float(value)

    offset = str(value).strip().lower()

    if offset.endswith("ms"):
        return float(offset[:-2]) / 1000.0

    if offset.endswith("s"):
        return float(offset[:-1])

    return float(offset)


def _normalize_language_code(
    value: Any,
) -> str | None:
    """Normalize an optional provider language code."""

    if value is None:
        return None

    normalized_value = str(value).strip().lower()

    if not normalized_value:
        return None

    language_aliases = {
        "english": "en",
        "hindi": "hi",
        "urdu": "ur",
        "spanish": "es",
        "french": "fr",
        "german": "de",
        "italian": "it",
        "portuguese": "pt",
        "bengali": "bn",
        "marathi": "mr",
        "tamil": "ta",
        "telugu": "te",
        "gujarati": "gu",
        "punjabi": "pa",
    }

    return language_aliases.get(
        normalized_value,
        normalized_value,
    )


def _extract_annotation_language(
    annotation: dict[str, Any],
) -> str | None:
    """Extract a language code if Gemini provided one."""

    for field_name in (
        "language_code",
        "languageCode",
        "language",
    ):
        language_code = _normalize_language_code(
            annotation.get(field_name)
        )

        if language_code:
            return language_code

    return None


def _extract_annotation_speaker(
    annotation: dict[str, Any],
) -> str | None:
    """Extract a speaker label if Gemini provided one."""

    for field_name in (
        "speaker_label",
        "speakerLabel",
        "speaker",
    ):
        value = annotation.get(field_name)

        if value is not None:
            normalized_value = str(value).strip()

            if normalized_value:
                return normalized_value

    return None


def _extract_native_words(
    interaction_data: dict[str, Any],
) -> list:
    """Extract native Gemini word timestamp annotations."""

    words: list[TranscriptWord] = []

    for step in interaction_data.get(
        "steps",
        [],
    ):
        if not isinstance(step, dict):
            continue

        for content_item in step.get(
            "content",
            [],
        ):
            if not isinstance(content_item, dict):
                continue

            for annotation in content_item.get(
                "annotations",
                [],
            ):
                if not isinstance(annotation, dict):
                    continue

                if (
                    annotation.get("type")
                    != "word_info"
                ):
                    continue

                text = str(
                    annotation.get(
                        "text",
                        "",
                    )
                ).strip()

                start_offset = annotation.get(
                    "start_offset"
                )

                end_offset = annotation.get(
                    "end_offset"
                )

                if (
                    not text
                    or start_offset is None
                    or end_offset is None
                ):
                    continue

                try:
                    start_seconds = (
                        _parse_offset_seconds(
                            start_offset
                        )
                    )

                    end_seconds = (
                        _parse_offset_seconds(
                            end_offset
                        )
                    )

                except (
                    TypeError,
                    ValueError,
                ):
                    logger.warning(
                        "Skipping invalid word timestamp "
                        "annotation: %r",
                        annotation,
                    )
                    continue

                if (
                    start_seconds < 0
                    or end_seconds
                    <= start_seconds
                ):
                    continue

                words.append(
                    TranscriptWord(
                        word_id=(
                            f"word_{len(words) + 1}"
                        ),
                        text=text,
                        start_seconds=(
                            start_seconds
                        ),
                        end_seconds=(
                            end_seconds
                        ),
                        language_code=(
                            _extract_annotation_language(
                                annotation
                            )
                        ),
                        speaker_label=(
                            _extract_annotation_speaker(
                                annotation
                            )
                        ),
                        confidence=None,
                    )
                )

    words.sort(
        key=lambda word: (
            word.start_seconds,
            word.end_seconds,
        )
    )

    return _remove_duplicate_words(words)


def _remove_duplicate_words(
    words: list[TranscriptWord],
) -> list:
    """
    Remove exact duplicate Gemini annotations.

    A duplicate has identical text and timestamp boundaries.
    """

    unique_words: list[TranscriptWord] = []
    seen_words: set[
        tuple[str, float, float]
    ] = set()

    for word in words:
        identity = (
            word.text,
            word.start_seconds,
            word.end_seconds,
        )

        if identity in seen_words:
            continue

        seen_words.add(identity)
        unique_words.append(word)

    return unique_words


def _most_common_value(
    values: list[str],
) -> str | None:
    """Return the most frequently occurring string."""

    if not values:
        return None

    return max(
        set(values),
        key=values.count,
    )


def _build_segments_from_words(
    *,
    words: list[TranscriptWord],
    fallback_language_code: str,
    maximum_gap_seconds: float = 1.25,
    maximum_segment_seconds: float = 15.0,
) -> list:
    """Group native Gemini words into timestamped segments."""

    if not words:
        return []

    groups: list[list[TranscriptWord]] = []
    current_group: list[TranscriptWord] = [
        words[0]
    ]

    for word in words[1:]:
        previous_word = current_group[-1]

        gap_seconds = (
            word.start_seconds
            - previous_word.end_seconds
        )

        current_duration = (
            word.end_seconds
            - current_group[0].start_seconds
        )

        language_changed = (
            word.language_code is not None
            and previous_word.language_code is not None
            and word.language_code
            != previous_word.language_code
        )

        speaker_changed = (
            word.speaker_label is not None
            and previous_word.speaker_label is not None
            and word.speaker_label
            != previous_word.speaker_label
        )

        if (
            gap_seconds > maximum_gap_seconds
            or current_duration
            > maximum_segment_seconds
            or language_changed
            or speaker_changed
        ):
            groups.append(current_group)
            current_group = [word]
        else:
            current_group.append(word)

    groups.append(current_group)

    segments: list[RawTranscriptSegment] = []

    for segment_index, group in enumerate(
        groups,
        start=1,
    ):
        segment_id = (
            f"segment_{segment_index}"
        )

        language_codes = [
            word.language_code
            for word in group
            if word.language_code
        ]

        speaker_labels = [
            word.speaker_label
            for word in group
            if word.speaker_label
        ]

        segment_language = (
            _most_common_value(
                language_codes
            )
            or fallback_language_code
        )

        segment_speaker = (
            _most_common_value(
                speaker_labels
            )
        )

        segment_words: list[
            TranscriptWord
        ] = []

        previous_word_end = (
            group[0].start_seconds
        )

        for word_index, word in enumerate(
            group,
            start=1,
        ):
            adjusted_start = max(
                word.start_seconds,
                previous_word_end,
            )

            adjusted_end = max(
                word.end_seconds,
                adjusted_start + 0.001,
            )

            normalized_word = word.model_copy(
                update={
                    "word_id": (
                        f"{segment_id}_word_"
                        f"{word_index}"
                    ),
                    "start_seconds": (
                        adjusted_start
                    ),
                    "end_seconds": adjusted_end,
                    "language_code": (
                        word.language_code
                        or segment_language
                    ),
                    "speaker_label": (
                        word.speaker_label
                        or segment_speaker
                    ),
                }
            )

            segment_words.append(
                normalized_word
            )

            previous_word_end = (
                normalized_word.end_seconds
            )

        segment_text = " ".join(
            word.text
            for word in segment_words
        ).strip()

        segments.append(
            RawTranscriptSegment(
                segment_id=segment_id,
                start_seconds=(
                    segment_words[0]
                    .start_seconds
                ),
                end_seconds=(
                    segment_words[-1]
                    .end_seconds
                ),
                text=segment_text,
                language_code=(
                    segment_language
                ),
                speaker_label=(
                    segment_speaker
                ),
                confidence=None,
                words=segment_words,
            )
        )

    return segments


def _extract_detected_languages(
    words: list[TranscriptWord],
) -> list:
    """Return language codes exposed by word annotations."""

    return list(
        dict.fromkeys(
            word.language_code
            for word in words
            if word.language_code
        )
    )


def _delete_uploaded_file(
    *,
    client: genai.Client,
    uploaded_file_name: str | None,
) -> TranscriptionError | None:
    """Delete the remotely uploaded Gemini file."""

    if not uploaded_file_name:
        return None

    try:
        client.files.delete(
            name=uploaded_file_name
        )

    except Exception as exc:
        logger.exception(
            "Gemini uploaded-file cleanup failed"
        )

        return create_transcription_error(
            component=COMPONENT_NAME,
            error_code=(
                TranscriptionErrorCode
                .REMOTE_FILE_CLEANUP_FAILED
            ),
            message=(
                "The Gemini uploaded audio file could not "
                "be deleted: "
                f"{_sanitize_exception_message(exc)}"
            ),
            user_message=(
                "The remote transcription file could not "
                "be cleaned up automatically."
            ),
            retryable=True,
            details={
                "uploaded_file_name": (
                    uploaded_file_name
                ),
            },
        )

    return None


def recognize_speech(
    request: SpeechRecognitionRequest,
) -> SpeechRecognitionResult:
    """
    Transcribe normalized audio through Gemini 3.5 Transcribe.

    The tool:
    - validates the local WAV file,
    - uploads it to Gemini,
    - requests verbatim transcription and word timestamps,
    - extracts native timestamp annotations,
    - groups timestamped words into segments,
    - removes the uploaded remote file.
    """

    logger.info(
        "Gemini Speech Recognition Tool started"
    )

    settings = get_settings()

    model_name = (
        settings.gemini_transcription_model
    )

    try:
        validated_request = (
            SpeechRecognitionRequest
            .model_validate(request)
        )

    except ValidationError as exc:
        return _failure_result(
            model_name=model_name,
            error_code=(
                TranscriptionErrorCode.INVALID_REQUEST
            ),
            message=(
                "The speech-recognition request failed "
                f"Pydantic validation: {exc}"
            ),
            user_message=(
                "The speech-recognition request is invalid."
            ),
            retryable=False,
        )

    if (
        validated_request.audio_duration_seconds
        > settings.maximum_media_duration_seconds
    ):
        return _failure_result(
            model_name=model_name,
            error_code=(
                TranscriptionErrorCode
                .INVALID_AUDIO_DURATION
            ),
            message=(
                "Audio duration exceeds the configured "
                "transcription limit."
            ),
            user_message=(
                "The audio is too long for transcription."
            ),
            retryable=False,
            details={
                "audio_duration_seconds": (
                    validated_request
                    .audio_duration_seconds
                ),
                "maximum_duration_seconds": (
                    settings
                    .maximum_media_duration_seconds
                ),
            },
        )

    try:
        audio_path = validate_temporary_path(
            validated_request.audio_path
        )

    except Exception as exc:
        return _failure_result(
            model_name=model_name,
            error_code=(
                TranscriptionErrorCode.INVALID_AUDIO_PATH
            ),
            message=(
                "The transcription audio path failed "
                f"temporary-storage validation: {exc}"
            ),
            user_message=(
                "The transcription audio path is invalid."
            ),
            retryable=False,
        )

    audio_validation_failure = _validate_audio_file(
        audio_path=audio_path,
        model_name=model_name,
    )

    if audio_validation_failure is not None:
        return audio_validation_failure

    try:
        client = _create_gemini_client()

    except ValueError as exc:
        return _failure_result(
            model_name=model_name,
            error_code=(
                TranscriptionErrorCode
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
                TranscriptionErrorCode
                .TRANSCRIPTION_API_FAILED
            ),
            message=(
                "The Gemini client could not be created: "
                f"{_sanitize_exception_message(exc)}"
            ),
            user_message=(
                "The transcription service could not be "
                "initialized."
            ),
            retryable=False,
        )

    uploaded_file_name: str | None = None

    try:
        try:
            uploaded_audio = client.files.upload(
                file=str(audio_path),
                config={
                    "mime_type": "audio/wav",
                },
            )

            uploaded_file_name = getattr(
                uploaded_audio,
                "name",
                None,
            )

            uploaded_file_uri = getattr(
                uploaded_audio,
                "uri",
                None,
            )

            uploaded_mime_type = (
                getattr(
                    uploaded_audio,
                    "mime_type",
                    None,
                )
                or "audio/wav"
            )

            if not uploaded_file_uri:
                return _failure_result(
                    model_name=model_name,
                    error_code=(
                        TranscriptionErrorCode
                        .REMOTE_FILE_INVALID
                    ),
                    message=(
                        "Gemini uploaded the audio but did "
                        "not return a file URI."
                    ),
                    user_message=(
                        "The uploaded audio could not be "
                        "prepared for transcription."
                    ),
                    retryable=True,
                )

        except Exception as exc:
            return _classify_gemini_error(
                exception=exc,
                model_name=model_name,
                operation="audio_upload",
            )

        transcription_mode: dict[str, Any] = {
            "type": "verbatim",
        }

        if (
            validated_request
            .include_word_timestamps
        ):
            transcription_mode[
                "timestamp_granularities"
            ] = [
                "word",
            ]

        if (
            validated_request
            .enable_speaker_diarization
        ):
            transcription_mode[
                "diarization_mode"
            ] = "speaker"

        try:
            interaction = (
                client.interactions.create(
                    model=model_name,
                    input=[
                        {
                            "type": "audio",
                            "uri": (
                                uploaded_file_uri
                            ),
                            "mime_type": (
                                uploaded_mime_type
                            ),
                        },
                    ],
                    generation_config={
                        "transcription_config": {
                            "custom_vocabulary": (
                                validated_request
                                .custom_vocabulary
                            ),
                            "mode": (
                                transcription_mode
                            ),
                        },
                    },
                )
            )

        except Exception as exc:
            return _classify_gemini_error(
                exception=exc,
                model_name=model_name,
                operation="transcription",
            )

        response_text = getattr(
            interaction,
            "output_text",
            None,
        )

        if not isinstance(
            response_text,
            str,
        ):
            return _failure_result(
                model_name=model_name,
                error_code=(
                    TranscriptionErrorCode
                    .INVALID_TRANSCRIPTION_RESPONSE
                ),
                message=(
                    "Gemini returned no textual "
                    "transcription output."
                ),
                user_message=(
                    "The transcription service returned "
                    "an invalid response."
                ),
                retryable=False,
            )

        transcript = response_text.strip()

        if not transcript:
            return _failure_result(
                model_name=model_name,
                error_code=(
                    TranscriptionErrorCode
                    .EMPTY_TRANSCRIPT
                ),
                message=(
                    "Gemini returned an empty transcript."
                ),
                user_message=(
                    "No speech transcript could be "
                    "generated."
                ),
                retryable=False,
            )

        try:
            interaction_data = (
                interaction.model_dump(
                    mode="json",
                    exclude_none=True,
                )
            )

        except Exception as exc:
            return _failure_result(
                model_name=model_name,
                error_code=(
                    TranscriptionErrorCode
                    .INVALID_TRANSCRIPTION_RESPONSE
                ),
                message=(
                    "The Gemini interaction response "
                    "could not be serialized: "
                    f"{exc}"
                ),
                user_message=(
                    "The transcription response could not "
                    "be validated."
                ),
                retryable=False,
            )

        native_words = _extract_native_words(
            interaction_data
        )

        if (
            validated_request
            .include_word_timestamps
            and not native_words
        ):
            return _failure_result(
                model_name=model_name,
                error_code=(
                    TranscriptionErrorCode
                    .INVALID_TRANSCRIPTION_RESPONSE
                ),
                message=(
                    "Gemini returned transcript text but "
                    "no valid word timestamp annotations."
                ),
                user_message=(
                    "The transcript was generated, but "
                    "timestamp information was unavailable."
                ),
                retryable=False,
                details={
                    "transcript_available": True,
                    "transcript_length": len(
                        transcript
                    ),
                },
            )

        detected_languages = (
            _extract_detected_languages(
                native_words
            )
        )

        timestamp_language_available = bool(
            detected_languages
        )

        primary_language = (
            _most_common_value(
                [
                    word.language_code
                    for word in native_words
                    if word.language_code
                ]
            )
            or validated_request
            .expected_language
        )

        segments = _build_segments_from_words(
            words=native_words,
            fallback_language_code=(
                primary_language
            ),
        )

        if not segments:
            return _failure_result(
                model_name=model_name,
                error_code=(
                    TranscriptionErrorCode
                    .INVALID_TRANSCRIPTION_RESPONSE
                ),
                message=(
                    "Gemini returned transcript text but "
                    "no valid timestamped segments could "
                    "be constructed."
                ),
                user_message=(
                    "The transcript was generated, but "
                    "timestamped segments were unavailable."
                ),
                retryable=False,
            )

        if primary_language not in detected_languages:
            detected_languages.insert(
                0,
                primary_language,
            )

        code_switching_detected = (
            len(
                set(detected_languages)
            )
            > 1
        )

        warnings: list[str] = []

        if not timestamp_language_available:
            warnings.append(
                "Gemini provided word timestamps but did "
                "not expose per-word language labels. "
                "The expected language was used as the "
                "segment-language fallback."
            )

        result = SpeechRecognitionResult(
            status="success",
            provider="gemini",
            model_name=model_name,
            primary_language=(
                primary_language
            ),
            primary_language_confidence=None,
            english_probability=None,
            transcript=transcript,
            segments=segments,
            code_switching_detected=(
                code_switching_detected
            ),
            detected_language_codes=(
                detected_languages
            ),
            warnings=warnings,
        )

        logger.info(
            "Gemini Speech Recognition Tool completed "
            "with %s timestamped words and %s segments",
            len(native_words),
            len(segments),
        )

        return result

    finally:
        cleanup_error = _delete_uploaded_file(
            client=client,
            uploaded_file_name=(
                uploaded_file_name
            ),
        )

        if cleanup_error is not None:
            logger.warning(
                "Gemini remote-file cleanup failed: %s",
                cleanup_error.message,
            )
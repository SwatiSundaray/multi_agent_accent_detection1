import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import uuid4

from langgraph.graph import (
    END,
    START,
    StateGraph,
)
from langgraph.graph.state import (
    CompiledStateGraph,
)
from pydantic import ValidationError

from agents.acoustic_analysis_agent import (
    run_acoustic_analysis,
)
from agents.linguistic_analysis_agent import (
    run_linguistic_analysis_agent,
)
from agents.speech_to_text_agent import (
    run_speech_to_text_agent,
)
from agents.video_processing_agent import (
    run_video_processing_agent,
)
from graph.routing import (
    route_after_acoustic_analysis,
    route_after_linguistic_analysis,
    route_after_parallel_join,
    route_after_speech_to_text,
    route_after_video_processing,
)
from graph.state import (
    AccentDetectionState,
)
from models.acoustic_models import (
    AcousticAnalysisRequest,
    AcousticAnalysisResult,
)
from models.error_models import (
    AcousticAnalysisErrorCode,
    LinguisticAnalysisErrorCode,
    TranscriptionErrorCode,
    VideoProcessingErrorCode,
    create_acoustic_analysis_error,
    create_linguistic_analysis_error,
    create_transcription_error,
    create_video_processing_error,
)
from models.linguistic_models import (
    LinguisticAnalysisRequest,
    LinguisticAnalysisResult,
)
from models.transcription_models import (
    SpeechToTextRequest,
    TranscriptSegment,
    TranscriptionResult,
)
from models.video_models import (
    ToolStatus,
    VideoProcessingRequest,
    VideoProcessingResult,
)


logger = logging.getLogger(__name__)


VIDEO_PROCESSING_NODE = (
    "video_processing_agent"
)

SPEECH_TO_TEXT_NODE = (
    "speech_to_text_agent"
)

LINGUISTIC_ANALYSIS_NODE = (
    "linguistic_analysis_agent"
)

ACOUSTIC_ANALYSIS_NODE = (
    "acoustic_analysis_agent"
)

LINGUISTIC_BRANCH_COMPLETE_NODE = (
    "linguistic_branch_complete"
)

ACOUSTIC_BRANCH_COMPLETE_NODE = (
    "acoustic_branch_complete"
)

PARALLEL_JOIN_NODE = (
    "parallel_classification_join"
)


def _append_error(
    state: AccentDetectionState,
    error: dict[str, Any],
) -> list[dict[str, Any]]:
    """Append one structured workflow error."""

    existing_errors = (
        state.get(
            "errors"
        )
        or []
    )

    return [
        *existing_errors,
        error,
    ]


def _is_positive_number(
    value: object,
) -> bool:
    """Return whether a value is finite and positive."""

    return bool(
        isinstance(
            value,
            (int, float),
        )
        and not isinstance(
            value,
            bool,
        )
        and math.isfinite(
            float(value)
        )
        and float(value) > 0.0
    )


def _normalize_messages(
    *message_groups: list[str],
) -> list[str]:
    """Normalize and deduplicate diagnostic messages."""

    return list(
        dict.fromkeys(
            message.strip()
            for group in message_groups
            for message in group
            if (
                isinstance(
                    message,
                    str,
                )
                and message.strip()
            )
        )
    )


def _build_invalid_video_state_update(
    state: AccentDetectionState,
    message: str,
) -> dict[str, Any]:
    """Build a controlled invalid Agent 1 update."""

    request_id = state.get(
        "request_id",
        "unknown_request",
    )

    error = create_video_processing_error(
        component=VIDEO_PROCESSING_NODE,
        error_code=(
            VideoProcessingErrorCode
            .INVALID_REQUEST
        ),
        message=message,
        user_message=(
            "The video-processing request is invalid."
        ),
        retryable=False,
    )

    error_data = error.model_dump(
        mode="json"
    )

    result = VideoProcessingResult(
        status=(
            ToolStatus.TERMINAL_FAILURE
        ),
        request_id=request_id,
        error=error,
    )

    return {
        "current_agent": (
            VIDEO_PROCESSING_NODE
        ),
        "workflow_status": (
            "terminal_failure"
        ),
        "video_processing_status": (
            "terminal_failure"
        ),
        "video_processing_result": (
            result.model_dump(
                mode="json"
            )
        ),
        "latest_error": error_data,
        "errors": _append_error(
            state=state,
            error=error_data,
        ),
    }


def _build_invalid_transcription_state_update(
    state: AccentDetectionState,
    message: str,
) -> dict[str, Any]:
    """
    Build an invalid Agent 2 branch update.

    Agent 2 runs in the linguistic branch. The node only writes
    transcription-specific fields and does not mutate shared
    workflow status during parallel execution.
    """

    request_id = state.get(
        "request_id",
        "unknown_request",
    )

    error = create_transcription_error(
        component=SPEECH_TO_TEXT_NODE,
        error_code=(
            TranscriptionErrorCode
            .INVALID_REQUEST
        ),
        message=message,
        user_message=(
            "The speech-to-text request is invalid."
        ),
        retryable=False,
    )

    error_data = error.model_dump(
        mode="json"
    )

    result = TranscriptionResult(
        status="terminal_failure",
        request_id=request_id,
        provider="gemini",
        model_name="gemini-3.5-transcribe",
        error=error,
    )

    return {
        "transcription_status": (
            "terminal_failure"
        ),
        "transcription_result": (
            result.model_dump(
                mode="json"
            )
        ),
        "transcription_attempt_count": (
            state.get(
                "transcription_attempt_count",
                0,
            )
        ),
        "linguistic_error": error_data,
    }


def _build_invalid_linguistic_state_update(
    state: AccentDetectionState,
    message: str,
) -> dict[str, Any]:
    """
    Build an invalid Agent 3 branch update.

    The update is branch-specific so it cannot conflict with
    simultaneous Agent 4 writes.
    """

    request_id = state.get(
        "request_id",
        "unknown_request",
    )

    error = create_linguistic_analysis_error(
        component=(
            LINGUISTIC_ANALYSIS_NODE
        ),
        error_code=(
            LinguisticAnalysisErrorCode
            .INVALID_REQUEST
        ),
        message=message,
        user_message=(
            "The linguistic-analysis request is invalid."
        ),
        retryable=False,
    )

    error_data = error.model_dump(
        mode="json"
    )

    result = LinguisticAnalysisResult(
        status="terminal_failure",
        request_id=request_id,
        error=error,
    )

    return {
        "linguistic_analysis_status": (
            "terminal_failure"
        ),
        "linguistic_analysis_result": (
            result.model_dump(
                mode="json"
            )
        ),
        "linguistic_error": error_data,
    }


def _build_invalid_acoustic_state_update(
    state: AccentDetectionState,
    message: str,
) -> dict[str, Any]:
    """
    Build an invalid Agent 4 branch update.

    The update is branch-specific so it cannot conflict with
    simultaneous Agent 2 or Agent 3 writes.
    """

    request_id = state.get(
        "request_id",
        "unknown_request",
    )

    error = create_acoustic_analysis_error(
        component=(
            ACOUSTIC_ANALYSIS_NODE
        ),
        error_code=(
            AcousticAnalysisErrorCode
            .INVALID_REQUEST
        ),
        message=message,
        user_message=(
            "The acoustic-analysis request is invalid."
        ),
        retryable=False,
    )

    error_data = error.model_dump(
        mode="json"
    )

    result = AcousticAnalysisResult(
        status="terminal_failure",
        request_id=request_id,
        total_audio_seconds=0.0,
        usable_speech_seconds=0.0,
        speech_ratio=0.0,
        audio_quality_score=0.0,
        expected_single_speaker=True,
        speaker_status="uncertain",
        selected_segments=[],
        selected_segment_ids=[],
        selected_audio_path=None,
        feature_schema_version=None,
        feature_names=[],
        feature_values=[],
        feature_artifact_path=None,
        feature_metadata_path=None,
        acoustic_evidence=[],
        reliability_score=0.0,
        warnings=[],
        limitations=[],
        error=error,
    )

    return {
        "acoustic_analysis_status": (
            "terminal_failure"
        ),
        "acoustic_analysis_result": (
            result.model_dump(
                mode="json"
            )
        ),
        "acoustic_error": error_data,
    }

def parallel_fan_out_node(
    state: AccentDetectionState,
) -> dict[str, Any]:
    """
    Launch the transcription and acoustic branches.

    The node intentionally returns no state update. Its two
    outgoing edges launch Agent 2 and Agent 4 from the same
    Agent 1 state snapshot.
    """

    del state

    logger.info(
        "Launching transcription and acoustic branches "
        "in parallel"
    )

    return {}
def video_processing_node(
    state: AccentDetectionState,
) -> dict[str, Any]:
    """Run Agent 1 and serialize its result."""

    logger.info(
        "Video Processing graph node started"
    )

    request_id = state.get(
        "request_id"
    )

    video_url = state.get(
        "video_url"
    )

    if not request_id:
        return _build_invalid_video_state_update(
            state=state,
            message=(
                "The graph state does not contain "
                "request_id."
            ),
        )

    if not video_url:
        return _build_invalid_video_state_update(
            state=state,
            message=(
                "The graph state does not contain "
                "video_url."
            ),
        )

    try:
        request = VideoProcessingRequest(
            request_id=request_id,
            video_url=video_url,
        )

    except ValidationError as exc:
        return _build_invalid_video_state_update(
            state=state,
            message=(
                "The Video Processing request could not "
                "be created from graph state: "
                f"{exc}"
            ),
        )

    result = run_video_processing_agent(
        request
    )

    result_data = result.model_dump(
        mode="json"
    )

    if (
        result.status
        == ToolStatus.SUCCESS.value
    ):
        if result.audio_path is None:
            return _build_invalid_video_state_update(
                state=state,
                message=(
                    "Agent 1 reported success without "
                    "returning audio_path."
                ),
            )

        if not _is_positive_number(
            result.duration_seconds
        ):
            return _build_invalid_video_state_update(
                state=state,
                message=(
                    "Agent 1 reported success without a "
                    "valid audio duration."
                ),
            )

        if not _is_positive_number(
            result.sample_rate_hz
        ):
            return _build_invalid_video_state_update(
                state=state,
                message=(
                    "Agent 1 reported success without a "
                    "valid sample rate."
                ),
            )

        if not _is_positive_number(
            result.channels
        ):
            return _build_invalid_video_state_update(
                state=state,
                message=(
                    "Agent 1 reported success without a "
                    "valid channel count."
                ),
            )

        logger.info(
            "Video Processing graph node completed "
            "successfully"
        )

        return {
            "current_agent": (
                VIDEO_PROCESSING_NODE
            ),
            "workflow_status": "running",
            "video_processing_status": (
                "success"
            ),
            "video_processing_result": (
                result_data
            ),
            "audio_path": str(
                result.audio_path
            ),
            "audio_duration_seconds": (
                result.duration_seconds
            ),
            "audio_sample_rate_hz": (
                result.sample_rate_hz
            ),
            "audio_channels": (
                result.channels
            ),
            "audio_codec": result.codec,
            "audio_file_size_bytes": (
                result.file_size_bytes
            ),
            "source_type": (
                result.source_type
            ),
            "source_id": (
                result.source_id
            ),
            "source_url": (
                result.source_url
            ),
            "agent3_branch_status": (
                "pending"
            ),
            "agent4_branch_status": (
                "pending"
            ),
            "agent3_branch_complete": False,
            "agent4_branch_complete": False,
            "parallel_join_complete": False,
            "join_ready": False,
            "joined_evidence_ready": False,
            "latest_error": None,
        }

    error = result.error

    if error is None:
        return _build_invalid_video_state_update(
            state=state,
            message=(
                "Agent 1 returned a failed status without "
                "a structured error."
            ),
        )

    error_data = error.model_dump(
        mode="json"
    )

    workflow_status = (
        "retryable_failure"
        if (
            result.status
            == ToolStatus
            .RETRYABLE_FAILURE
            .value
        )
        else "terminal_failure"
    )

    return {
        "current_agent": (
            VIDEO_PROCESSING_NODE
        ),
        "workflow_status": workflow_status,
        "video_processing_status": (
            result.status
        ),
        "video_processing_result": (
                result_data
            ),
        "latest_error": error_data,
        "errors": _append_error(
            state=state,
            error=error_data,
        ),
    }
VIDEO_PROCESSING_NODE = (
    "video_processing_agent"
)

PARALLEL_FAN_OUT_NODE = (
    "parallel_fan_out"
)

SPEECH_TO_TEXT_NODE = (
    "speech_to_text_agent"
)

def speech_to_text_node(
    state: AccentDetectionState,
) -> dict[str, Any]:
    """Run Agent 2 and serialize its branch-specific result."""

    logger.info(
        "Speech-to-Text graph node started"
    )

    request_id = state.get(
        "request_id"
    )

    audio_path = state.get(
        "audio_path"
    )

    audio_duration = state.get(
        "audio_duration_seconds"
    )

    if not request_id:
        return _build_invalid_transcription_state_update(
            state=state,
            message=(
                "The graph state does not contain "
                "request_id."
            ),
        )

    if not audio_path:
        return _build_invalid_transcription_state_update(
            state=state,
            message=(
                "The graph state does not contain "
                "audio_path."
            ),
        )

    if not _is_positive_number(
        audio_duration
    ):
        return _build_invalid_transcription_state_update(
            state=state,
            message=(
                "The graph state does not contain a "
                "valid audio_duration_seconds value."
            ),
        )

    try:
        request = SpeechToTextRequest(
            request_id=request_id,
            audio_path=Path(
                audio_path
            ),
            audio_duration_seconds=float(
                audio_duration
            ),
            expected_language="en",
        )

    except ValidationError as exc:
        return _build_invalid_transcription_state_update(
            state=state,
            message=(
                "The Speech-to-Text request could not "
                "be created from graph state: "
                f"{exc}"
            ),
        )

    result = run_speech_to_text_agent(
        request
    )

    result_data = result.model_dump(
        mode="json"
    )

    if result.status in {
        "success",
        "limited",
        "non_english",
        "insufficient_evidence",
    }:
        logger.info(
            "Speech-to-Text graph node completed with "
            "controlled status %s",
            result.status,
        )

        return {
            "transcription_status": (
                result.status
            ),
            "transcription_result": (
                result_data
            ),
            "full_transcript": (
                result.transcript
            ),
            "transcript_segments": [
                segment.model_dump(
                    mode="json"
                )
                for segment in result.segments
            ],
            "english_segment_ids": list(
                result.english_segment_ids
            ),
            "excluded_segment_ids": list(
                result.excluded_segment_ids
            ),
            "detected_language": (
                result.language_code
            ),
            "language_confidence": (
                result.language_confidence
            ),
            "english_probability": (
                result.english_probability
            ),
            "code_switching_detected": (
                result.code_switching_detected
            ),
            "transcription_quality_score": (
                result.quality_score
            ),
            "transcription_usable_speech_seconds": (
                result.usable_speech_seconds
            ),
            "transcription_warnings": list(
                result.warnings
            ),
            "transcription_limitations": list(
                result.limitations
            ),
            "linguistic_error": None,
        }

    error = result.error

    if error is None:
        return _build_invalid_transcription_state_update(
            state=state,
            message=(
                "Agent 2 returned a failed status "
                "without a structured error."
            ),
        )

    error_data = error.model_dump(
        mode="json"
    )

    attempt_count = state.get(
        "transcription_attempt_count",
        0,
    )

    if (
        not isinstance(
            attempt_count,
            int,
        )
        or isinstance(
            attempt_count,
            bool,
        )
    ):
        attempt_count = 0

    attempt_count += 1

    return {
        "transcription_status": (
            result.status
        ),
        "transcription_result": (
            result_data
        ),
        "transcription_attempt_count": (
            attempt_count
        ),
        "linguistic_error": error_data,
    }


def _deserialize_transcript_segments(
    segment_data: list[
        dict[str, Any]
    ],
) -> list:
    """Convert serialized data to transcript models."""

    return [
        TranscriptSegment.model_validate(
            segment
        )
        for segment in segment_data
    ]


def linguistic_analysis_node(
    state: AccentDetectionState,
) -> dict[str, Any]:
    """Run Agent 3 and serialize its branch-specific result."""

    logger.info(
        "Linguistic Analysis graph node started"
    )

    request_id = state.get(
        "request_id"
    )

    transcript = state.get(
        "full_transcript"
    )

    segment_data = (
        state.get(
            "transcript_segments"
        )
        or []
    )

    english_segment_ids = (
        state.get(
            "english_segment_ids"
        )
        or []
    )

    transcription_status = state.get(
        "transcription_status"
    )

    transcription_quality_score = (
        state.get(
            "transcription_quality_score"
        )
    )

    content_context = (
        state.get(
            "content_context"
        )
        or "unknown"
    )

    if not request_id:
        return _build_invalid_linguistic_state_update(
            state=state,
            message=(
                "The graph state does not contain "
                "request_id."
            ),
        )

    if (
        not isinstance(
            transcript,
            str,
        )
        or not transcript.strip()
    ):
        return _build_invalid_linguistic_state_update(
            state=state,
            message=(
                "The graph state does not contain a "
                "usable transcript."
            ),
        )

    if (
        not isinstance(
            segment_data,
            list,
        )
        or not segment_data
        or not all(
            isinstance(
                segment,
                dict,
            )
            for segment in segment_data
        )
    ):
        return _build_invalid_linguistic_state_update(
            state=state,
            message=(
                "The graph state does not contain valid "
                "timestamped transcript segments."
            ),
        )

    if (
        not isinstance(
            english_segment_ids,
            list,
        )
        or not english_segment_ids
    ):
        return _build_invalid_linguistic_state_update(
            state=state,
            message=(
                "The graph state does not contain "
                "eligible English segment IDs."
            ),
        )

    if transcription_status not in {
        "success",
        "limited",
    }:
        return _build_invalid_linguistic_state_update(
            state=state,
            message=(
                "Agent 3 received an unsupported "
                "transcription status: "
                f"{transcription_status!r}."
            ),
        )

    if (
        not isinstance(
            transcription_quality_score,
            (int, float),
        )
        or isinstance(
            transcription_quality_score,
            bool,
        )
        or not math.isfinite(
            float(
                transcription_quality_score
            )
        )
        or not 0.0
        <= float(
            transcription_quality_score
        )
        <= 1.0
    ):
        return _build_invalid_linguistic_state_update(
            state=state,
            message=(
                "The graph state does not contain a "
                "valid transcription quality score."
            ),
        )

    try:
        transcript_segments = (
            _deserialize_transcript_segments(
                segment_data
            )
        )

        request = LinguisticAnalysisRequest(
            request_id=request_id,
            transcript=transcript,
            segments=transcript_segments,
            english_segment_ids=(
                english_segment_ids
            ),
            transcription_status=(
                transcription_status
            ),
            transcription_quality_score=float(
                transcription_quality_score
            ),
            content_context=content_context,
            transcription_warnings=(
                state.get(
                    "transcription_warnings"
                )
                or []
            ),
            transcription_limitations=(
                state.get(
                    "transcription_limitations"
                )
                or []
            ),
        )

    except ValidationError as exc:
        return _build_invalid_linguistic_state_update(
            state=state,
            message=(
                "The Linguistic Analysis request could "
                "not be created from graph state: "
                f"{exc}"
            ),
        )

    result = run_linguistic_analysis_agent(
        request
    )

    result_data = result.model_dump(
        mode="json"
    )

    if result.status in {
        "success",
        "limited",
        "no_useful_indicators",
        "insufficient_evidence",
        "non_english",
    }:
        return {
            "linguistic_analysis_status": (
                result.status
            ),
            "linguistic_analysis_result": (
                result_data
            ),
            "content_context": (
                result.content_context
            ),
            "linguistic_candidate_diagnostics": [
                diagnostic.model_dump(
                    mode="json"
                )
                for diagnostic
                in result.candidate_diagnostics
            ],
            "linguistic_evidence": [
                evidence.model_dump(
                    mode="json"
                )
                for evidence in result.evidence
            ],
            "linguistic_overall_quality": (
                result.overall_quality
            ),
            "linguistic_analyzed_segment_ids": list(
                result.analyzed_segment_ids
            ),
            "linguistic_candidate_count": (
                result.candidate_count
            ),
            "linguistic_verified_candidate_count": (
                result.verified_candidate_count
            ),
            "linguistic_rejected_candidate_count": (
                result.rejected_candidate_count
            ),
            "linguistic_warnings": list(
                result.warnings
            ),
            "linguistic_limitations": list(
                result.limitations
            ),
            "linguistic_error": None,
        }

    error = result.error

    if error is None:
        return _build_invalid_linguistic_state_update(
            state=state,
            message=(
                "Agent 3 returned a failed status "
                "without a structured error."
            ),
        )

    error_data = error.model_dump(
        mode="json"
    )

    attempt_count = state.get(
        "linguistic_analysis_attempt_count",
        0,
    )

    if (
        not isinstance(
            attempt_count,
            int,
        )
        or isinstance(
            attempt_count,
            bool,
        )
    ):
        attempt_count = 0

    attempt_count += 1

    return {
        "linguistic_analysis_status": (
            result.status
        ),
        "linguistic_analysis_result": (
            result_data
        ),
        "linguistic_analysis_attempt_count": (
            attempt_count
        ),
        "linguistic_error": error_data,
    }


def acoustic_analysis_node(
    state: AccentDetectionState,
) -> dict[str, Any]:
    """Run Agent 4 and serialize its branch-specific result."""

    logger.info(
        "Acoustic Analysis graph node started"
    )

    request_id = state.get(
        "request_id"
    )

    audio_path = state.get(
        "audio_path"
    )

    audio_duration_seconds = state.get(
        "audio_duration_seconds"
    )

    sample_rate_hz = state.get(
        "audio_sample_rate_hz"
    )

    channels = state.get(
        "audio_channels"
    )

    if not request_id:
        return _build_invalid_acoustic_state_update(
            state=state,
            message=(
                "The graph state does not contain "
                "request_id."
            ),
        )

    if (
        not isinstance(
            audio_path,
            str,
        )
        or not audio_path.strip()
    ):
        return _build_invalid_acoustic_state_update(
            state=state,
            message=(
                "The graph state does not contain "
                "audio_path."
            ),
        )

    if not _is_positive_number(
        audio_duration_seconds
    ):
        return _build_invalid_acoustic_state_update(
            state=state,
            message=(
                "The graph state does not contain a "
                "valid audio_duration_seconds value."
            ),
        )

    if not _is_positive_number(
        sample_rate_hz
    ):
        return _build_invalid_acoustic_state_update(
            state=state,
            message=(
                "The graph state does not contain a "
                "valid audio_sample_rate_hz value."
            ),
        )

    if not _is_positive_number(
        channels
    ):
        return _build_invalid_acoustic_state_update(
            state=state,
            message=(
                "The graph state does not contain a "
                "valid audio_channels value."
            ),
        )

    try:
        request = AcousticAnalysisRequest(
            request_id=request_id,
            audio_path=Path(
                audio_path
            ),
            audio_duration_seconds=float(
                audio_duration_seconds
            ),
            sample_rate_hz=int(
                sample_rate_hz
            ),
            channels=int(
                channels
            ),
            expected_single_speaker=True,
            # Phase 1 has no diarization. The workflow currently
            # assumes one target speaker after normalized input
            # validation. Replace this when diarization is added.
            speaker_status="single_speaker",
            minimum_usable_speech_seconds=10.0,
            target_usable_speech_seconds=30.0,
            maximum_analyzed_speech_seconds=60.0,
            feature_schema_version=(
                "acoustic_features_v1"
            ),
        )

    except ValidationError as exc:
        return _build_invalid_acoustic_state_update(
            state=state,
            message=(
                "The Acoustic Analysis request could not "
                "be created from graph state: "
                f"{exc}"
            ),
        )

    result = run_acoustic_analysis(
        request
    )

    result_data = result.model_dump(
        mode="json"
    )

    if result.status in {
        "success",
        "limited",
        "insufficient_evidence",
        "review_required",
    }:
        return {
            "acoustic_analysis_status": (
                result.status
            ),
            "acoustic_analysis_result": (
                result_data
            ),
            "acoustic_audio_quality_score": (
                result.audio_quality_score
            ),
            "acoustic_selected_segments": [
                segment.model_dump(
                    mode="json"
                )
                for segment
                in result.selected_segments
            ],
            "acoustic_selected_segment_ids": list(
                result.selected_segment_ids
            ),
            "acoustic_usable_speech_seconds": (
                result.usable_speech_seconds
            ),
            "acoustic_speech_ratio": (
                result.speech_ratio
            ),
            "acoustic_selected_audio_path": (
                str(
                    result.selected_audio_path
                )
                if (
                    result.selected_audio_path
                    is not None
                )
                else None
            ),
            "acoustic_expected_single_speaker": (
                result.expected_single_speaker
            ),
            "acoustic_speaker_status": (
                result.speaker_status
            ),
            "acoustic_feature_schema_version": (
                result.feature_schema_version
            ),
            "acoustic_feature_names": list(
                result.feature_names
            ),
            "acoustic_feature_values": list(
                result.feature_values
            ),
            "acoustic_feature_artifact_path": (
                str(
                    result.feature_artifact_path
                )
                if (
                    result.feature_artifact_path
                    is not None
                )
                else None
            ),
            "acoustic_feature_metadata_path": (
                str(
                    result.feature_metadata_path
                )
                if (
                    result.feature_metadata_path
                    is not None
                )
                else None
            ),
            "acoustic_evidence": [
                evidence.model_dump(
                    mode="json"
                )
                for evidence
                in result.acoustic_evidence
            ],
            "acoustic_reliability_score": (
                result.reliability_score
            ),
            "acoustic_warnings": list(
                result.warnings
            ),
            "acoustic_limitations": list(
                result.limitations
            ),
            "acoustic_error": None,
        }

    error = result.error

    if error is None:
        return _build_invalid_acoustic_state_update(
            state=state,
            message=(
                "Agent 4 returned a failed status "
                "without a structured error."
            ),
        )

    error_data = error.model_dump(
        mode="json"
    )

    attempt_count = state.get(
        "acoustic_analysis_attempt_count",
        0,
    )

    if (
        not isinstance(
            attempt_count,
            int,
        )
        or isinstance(
            attempt_count,
            bool,
        )
    ):
        attempt_count = 0

    attempt_count += 1

    return {
        "acoustic_analysis_status": (
            result.status
        ),
        "acoustic_analysis_result": (
            result_data
        ),
        "acoustic_analysis_attempt_count": (
            attempt_count
        ),
        "acoustic_error": error_data,
    }


def complete_linguistic_branch_node(
    state: AccentDetectionState,
) -> dict[str, Any]:
    """
    Mark the linguistic branch complete.

    This node can be reached from:
    - an Agent 3 controlled result, or
    - an Agent 2 controlled result where Agent 3 was skipped.
    """

    linguistic_status = state.get(
        "linguistic_analysis_status"
    )

    if (
        not isinstance(
            linguistic_status,
            str,
        )
        or not linguistic_status
    ):
        transcription_status = state.get(
            "transcription_status"
        )

        if transcription_status == "non_english":
            linguistic_status = "non_english"

        else:
            linguistic_status = (
                "insufficient_evidence"
            )

    linguistic_limitations = list(
        state.get(
            "linguistic_limitations"
        )
        or []
    )

    if (
        state.get(
            "linguistic_analysis_result"
        )
        is None
    ):
        transcription_limitations = list(
            state.get(
                "transcription_limitations"
            )
            or []
        )

        linguistic_limitations = (
            _normalize_messages(
                linguistic_limitations,
                transcription_limitations,
                [
                    (
                        "The linguistic branch completed "
                        "without Agent 3 evidence."
                    )
                ],
            )
        )

    logger.info(
        "Linguistic branch completed with status %s",
        linguistic_status,
    )

    return {
        "agent3_branch_status": "complete",
        "agent3_branch_complete": True,
        "linguistic_analysis_status": (
            linguistic_status
        ),
        "linguistic_limitations": (
            linguistic_limitations
        ),
    }


def complete_acoustic_branch_node(
    state: AccentDetectionState,
) -> dict[str, Any]:
    """Mark the acoustic branch complete."""

    acoustic_status = state.get(
        "acoustic_analysis_status"
    )

    if (
        not isinstance(
            acoustic_status,
            str,
        )
        or not acoustic_status
    ):
        acoustic_status = (
            "terminal_failure"
        )

    logger.info(
        "Acoustic branch completed with status %s",
        acoustic_status,
    )

    return {
        "agent4_branch_status": "complete",
        "agent4_branch_complete": True,
        "acoustic_analysis_status": (
            acoustic_status
        ),
    }


def parallel_join_node(
    state: AccentDetectionState,
) -> dict[str, Any]:
    """
    Synchronize Agent 3 and Agent 4 outputs.

    During Phase 2, this node prepares joined state and then
    routes directly to END. Agent 5 will later consume the two
    branch results.
    """

    agent3_complete = state.get(
        "agent3_branch_complete",
        False,
    )

    agent4_complete = state.get(
        "agent4_branch_complete",
        False,
    )

    if (
        agent3_complete is not True
        or agent4_complete is not True
    ):
        return {
            "join_ready": False,
            "parallel_join_complete": False,
            "joined_evidence_ready": False,
            "parallel_join_status": (
                "running"
            ),
        }

    linguistic_status = state.get(
        "linguistic_analysis_status"
    )

    acoustic_status = state.get(
        "acoustic_analysis_status"
    )

    linguistic_error = state.get(
        "linguistic_error"
    )

    acoustic_error = state.get(
        "acoustic_error"
    )

    join_errors = [
        error
        for error in [
            linguistic_error,
            acoustic_error,
        ]
        if isinstance(
            error,
            dict,
        )
    ]

    join_warnings = _normalize_messages(
        list(
            state.get(
                "linguistic_warnings"
            )
            or []
        ),
        list(
            state.get(
                "acoustic_warnings"
            )
            or []
        ),
    )

    join_limitations = _normalize_messages(
        list(
            state.get(
                "linguistic_limitations"
            )
            or []
        ),
        list(
            state.get(
                "acoustic_limitations"
            )
            or []
        ),
    )

    failure_statuses = {
        "retryable_failure",
        "terminal_failure",
    }

    if (
        linguistic_status
        in failure_statuses
        or acoustic_status
        in failure_statuses
        or join_errors
    ):
        join_status = "terminal_failure"
        joined_evidence_ready = False

    elif acoustic_status in {
        "insufficient_evidence",
        "review_required",
    }:
        join_status = acoustic_status
        joined_evidence_ready = False

    elif acoustic_status in {
        "success",
        "limited",
    }:
        if (
            acoustic_status == "limited"
            or linguistic_status
            in {
                "limited",
                "no_useful_indicators",
                "non_english",
                "insufficient_evidence",
            }
        ):
            join_status = "limited"

        else:
            join_status = "success"

        joined_evidence_ready = True

    else:
        join_status = "terminal_failure"
        joined_evidence_ready = False

    logger.info(
        "Parallel join completed: linguistic=%s, "
        "acoustic=%s, join=%s",
        linguistic_status,
        acoustic_status,
        join_status,
    )

    update: dict[str, Any] = {
        "current_agent": (
            PARALLEL_JOIN_NODE
        ),
        "workflow_status": join_status,
        "join_ready": True,
        "parallel_join_complete": True,
        "parallel_join_status": join_status,
        "joined_evidence_ready": (
            joined_evidence_ready
        ),
        "join_linguistic_status": (
            linguistic_status
        ),
        "join_acoustic_status": (
            acoustic_status
        ),
        "join_warnings": join_warnings,
        "join_limitations": (
            join_limitations
        ),
        "join_errors": join_errors,
    }

    if join_errors:
        update["errors"] = [
            *list(
                state.get(
                    "errors"
                )
                or []
            ),
            *join_errors,
        ]

        update["latest_error"] = (
            join_errors[-1]
        )

    else:
        update["latest_error"] = None

    return update


@lru_cache(maxsize=1)
def build_workflow() -> CompiledStateGraph:
    """
    Build and compile the parallel Agent 1-4 workflow.

    Topology:

        START
          |
        Agent 1
          |
        Fan-out
         /    \
    Agent 2   Agent 4
       |         |
    Agent 3      |
       |         |
    Branch      Branch
    complete    complete
         \       /
        Parallel join
             |
            END

    Agent 5 is temporarily replaced by END.
    """

    workflow = StateGraph(
        AccentDetectionState
    )

    # ---------------------------------------------------------
    # Register nodes
    # ---------------------------------------------------------

    workflow.add_node(
        VIDEO_PROCESSING_NODE,
        video_processing_node,
    )

    workflow.add_node(
        PARALLEL_FAN_OUT_NODE,
        parallel_fan_out_node,
    )

    workflow.add_node(
        SPEECH_TO_TEXT_NODE,
        speech_to_text_node,
    )

    workflow.add_node(
        LINGUISTIC_ANALYSIS_NODE,
        linguistic_analysis_node,
    )

    workflow.add_node(
        ACOUSTIC_ANALYSIS_NODE,
        acoustic_analysis_node,
    )

    workflow.add_node(
        LINGUISTIC_BRANCH_COMPLETE_NODE,
        complete_linguistic_branch_node,
    )

    workflow.add_node(
        ACOUSTIC_BRANCH_COMPLETE_NODE,
        complete_acoustic_branch_node,
    )

    workflow.add_node(
        PARALLEL_JOIN_NODE,
        parallel_join_node,
    )

    # ---------------------------------------------------------
    # Entry point
    # ---------------------------------------------------------

    workflow.add_edge(
        START,
        VIDEO_PROCESSING_NODE,
    )

    # ---------------------------------------------------------
    # Agent 1 routing
    #
    # Every conditional destination must be one node name.
    # A list is not accepted by the installed LangGraph version.
    # ---------------------------------------------------------

    workflow.add_conditional_edges(
        VIDEO_PROCESSING_NODE,
        route_after_video_processing,
        {
            "launch_parallel_branches": (
                PARALLEL_FAN_OUT_NODE
            ),
            "retry_video_processing": END,
            "generate_failure_report": END,
        },
    )

    # ---------------------------------------------------------
    # Fan-out
    #
    # These two ordinary edges start Agent 2 and Agent 4 from
    # the same Agent 1 state snapshot.
    # ---------------------------------------------------------

    workflow.add_edge(
        PARALLEL_FAN_OUT_NODE,
        SPEECH_TO_TEXT_NODE,
    )

    workflow.add_edge(
        PARALLEL_FAN_OUT_NODE,
        ACOUSTIC_ANALYSIS_NODE,
    )

    # ---------------------------------------------------------
    # Linguistic branch: Agent 2 -> Agent 3
    # ---------------------------------------------------------

    workflow.add_conditional_edges(
        SPEECH_TO_TEXT_NODE,
        route_after_speech_to_text,
        {
            "run_linguistic_analysis": (
                LINGUISTIC_ANALYSIS_NODE
            ),
            "complete_linguistic_branch": (
                LINGUISTIC_BRANCH_COMPLETE_NODE
            ),
            "retry_speech_to_text": END,
            "generate_failure_report": END,
        },
    )

    workflow.add_conditional_edges(
        LINGUISTIC_ANALYSIS_NODE,
        route_after_linguistic_analysis,
        {
            "wait_at_parallel_join": (
                LINGUISTIC_BRANCH_COMPLETE_NODE
            ),
            "retry_linguistic_analysis": END,
            "generate_failure_report": END,
        },
    )

    # ---------------------------------------------------------
    # Acoustic branch: Agent 4
    # ---------------------------------------------------------

    workflow.add_conditional_edges(
        ACOUSTIC_ANALYSIS_NODE,
        route_after_acoustic_analysis,
        {
            "wait_at_parallel_join": (
                ACOUSTIC_BRANCH_COMPLETE_NODE
            ),
            "retry_acoustic_analysis": END,
            "generate_failure_report": END,
        },
    )

    # ---------------------------------------------------------
    # Synchronization barrier
    #
    # A list is valid here because it is the source of add_edge.
    # The join runs only after both completion nodes finish.
    # ---------------------------------------------------------

    workflow.add_edge(
        [
            LINGUISTIC_BRANCH_COMPLETE_NODE,
            ACOUSTIC_BRANCH_COMPLETE_NODE,
        ],
        PARALLEL_JOIN_NODE,
    )

    # ---------------------------------------------------------
    # Temporary post-join routing
    #
    # Agent 5 will later replace END for continue_to_agent5.
    # ---------------------------------------------------------

    workflow.add_conditional_edges(
        PARALLEL_JOIN_NODE,
        route_after_parallel_join,
        {
            "continue_to_agent5": END,
            "generate_failure_report": END,
            "wait_for_parallel_branches": END,
        },
    )

    compiled_workflow = (
        workflow.compile()
    )

    logger.info(
        "Parallel Agent 1-4 workflow compiled"
    )

    return compiled_workflow

def create_initial_state(
    video_url: str,
    request_id: str | None = None,
    content_context: str = "unknown",
) -> AccentDetectionState:
    """Create initial state for one workflow execution."""

    resolved_request_id = (
        request_id
        or uuid4().hex
    )

    return AccentDetectionState(
        request_id=resolved_request_id,
        video_url=video_url,
        current_agent=VIDEO_PROCESSING_NODE,
        workflow_status="pending",

        # Parallel control.
        agent3_branch_status="pending",
        agent4_branch_status="pending",
        agent3_branch_complete=False,
        agent4_branch_complete=False,
        parallel_join_complete=False,
        parallel_join_status=None,
        join_ready=False,
        joined_evidence_ready=False,

        # Agent 1.
        video_processing_result=None,
        video_processing_status=None,
        audio_path=None,
        audio_duration_seconds=None,
        audio_sample_rate_hz=None,
        audio_channels=None,
        audio_codec=None,
        audio_file_size_bytes=None,
        source_type=None,
        source_id=None,
        source_url=None,
        video_processing_attempt_count=0,
        video_processing_warnings=[],
        video_processing_limitations=[],

        # Agent 2.
        transcription_result=None,
        transcription_status=None,
        full_transcript=None,
        transcript_segments=[],
        english_segment_ids=[],
        excluded_segment_ids=[],
        detected_language=None,
        language_confidence=None,
        english_probability=None,
        code_switching_detected=None,
        transcription_quality_score=None,
        transcription_usable_speech_seconds=None,
        transcription_attempt_count=0,
        transcription_warnings=[],
        transcription_limitations=[],

        # Agent 3.
        content_context=content_context,
        linguistic_analysis_result=None,
        linguistic_analysis_status=None,
        linguistic_candidate_diagnostics=[],
        linguistic_evidence=[],
        linguistic_overall_quality=None,
        linguistic_analyzed_segment_ids=[],
        linguistic_candidate_count=0,
        linguistic_verified_candidate_count=0,
        linguistic_rejected_candidate_count=0,
        linguistic_analysis_attempt_count=0,
        linguistic_warnings=[],
        linguistic_limitations=[],
        linguistic_error=None,

        # Agent 4.
        acoustic_analysis_result=None,
        acoustic_analysis_status=None,
        acoustic_audio_quality_score=None,
        acoustic_selected_segments=[],
        acoustic_selected_segment_ids=[],
        acoustic_usable_speech_seconds=None,
        acoustic_speech_ratio=None,
        acoustic_selected_audio_path=None,
        acoustic_expected_single_speaker=True,
        acoustic_speaker_status="uncertain",
        acoustic_feature_schema_version=None,
        acoustic_feature_names=[],
        acoustic_feature_values=[],
        acoustic_feature_artifact_path=None,
        acoustic_feature_metadata_path=None,
        acoustic_evidence=[],
        acoustic_reliability_score=None,
        acoustic_analysis_attempt_count=0,
        acoustic_warnings=[],
        acoustic_limitations=[],
        acoustic_error=None,

        # Join.
        join_warnings=[],
        join_limitations=[],
        join_errors=[],
        join_linguistic_status=None,
        join_acoustic_status=None,

        # Shared workflow errors.
        errors=[],
        latest_error=None,
    )


def run_workflow(
    video_url: str,
    request_id: str | None = None,
    content_context: str = "unknown",
) -> AccentDetectionState:
    """Run the parallel Agent 1-4 workflow."""

    graph = build_workflow()

    initial_state = create_initial_state(
        video_url=video_url,
        request_id=request_id,
        content_context=content_context,
    )

    logger.info(
        "Starting parallel Agent 1-4 workflow for "
        "request %s",
        initial_state["request_id"],
    )

    final_state = graph.invoke(
        initial_state
    )

    return AccentDetectionState(
        **final_state
    )
from copy import deepcopy
from typing import Any

import pytest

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


def _create_base_state(
    **overrides: Any,
) -> AccentDetectionState:
    """Create a valid routing-test state."""

    state: AccentDetectionState = {
        "request_id": "routing_test",
        "video_url": (
            "https://example.com/test-video"
        ),
        "current_agent": (
            "video_processing_agent"
        ),
        "workflow_status": "running",

        # Parallel control.
        "agent3_branch_status": "pending",
        "agent4_branch_status": "pending",
        "agent3_branch_complete": False,
        "agent4_branch_complete": False,
        "parallel_join_complete": False,
        "parallel_join_status": None,
        "join_ready": False,
        "joined_evidence_ready": False,

        # Agent 1.
        "video_processing_result": None,
        "video_processing_status": None,
        "audio_path": (
            "storage/temp/routing_test/"
            "normalized_audio.wav"
        ),
        "audio_duration_seconds": 120.0,
        "audio_sample_rate_hz": 16_000,
        "audio_channels": 1,
        "audio_codec": "pcm_s16le",
        "audio_file_size_bytes": 1_000,
        "source_type": "url",
        "source_id": "test_source",
        "source_url": (
            "https://example.com/test-video"
        ),
        "video_processing_attempt_count": 0,
        "video_processing_warnings": [],
        "video_processing_limitations": [],

        # Agent 2.
        "transcription_result": None,
        "transcription_status": None,
        "full_transcript": None,
        "transcript_segments": [],
        "english_segment_ids": [],
        "excluded_segment_ids": [],
        "detected_language": None,
        "language_confidence": None,
        "english_probability": None,
        "code_switching_detected": None,
        "transcription_quality_score": None,
        "transcription_usable_speech_seconds": None,
        "transcription_attempt_count": 0,
        "transcription_warnings": [],
        "transcription_limitations": [],

        # Agent 3.
        "content_context": "unknown",
        "linguistic_analysis_result": None,
        "linguistic_analysis_status": None,
        "linguistic_candidate_diagnostics": [],
        "linguistic_evidence": [],
        "linguistic_overall_quality": None,
        "linguistic_analyzed_segment_ids": [],
        "linguistic_candidate_count": 0,
        "linguistic_verified_candidate_count": 0,
        "linguistic_rejected_candidate_count": 0,
        "linguistic_analysis_attempt_count": 0,
        "linguistic_warnings": [],
        "linguistic_limitations": [],
        "linguistic_error": None,

        # Agent 4.
        "acoustic_analysis_result": None,
        "acoustic_analysis_status": None,
        "acoustic_audio_quality_score": None,
        "acoustic_selected_segments": [],
        "acoustic_selected_segment_ids": [],
        "acoustic_usable_speech_seconds": None,
        "acoustic_speech_ratio": None,
        "acoustic_selected_audio_path": None,
        "acoustic_expected_single_speaker": True,
        "acoustic_speaker_status": "uncertain",
        "acoustic_feature_schema_version": None,
        "acoustic_feature_names": [],
        "acoustic_feature_values": [],
        "acoustic_feature_artifact_path": None,
        "acoustic_feature_metadata_path": None,
        "acoustic_evidence": [],
        "acoustic_reliability_score": None,
        "acoustic_analysis_attempt_count": 0,
        "acoustic_warnings": [],
        "acoustic_limitations": [],
        "acoustic_error": None,

        # Join.
        "join_warnings": [],
        "join_limitations": [],
        "join_errors": [],
        "join_linguistic_status": None,
        "join_acoustic_status": None,

        # Shared errors.
        "errors": [],
        "latest_error": None,
    }

    state.update(
        overrides
    )

    return state


def _create_video_result(
    status: str,
) -> dict[str, Any]:
    """Create a serialized Agent 1 routing result."""

    return {
        "status": status,
        "request_id": "routing_test",
    }


def _create_transcription_result(
    status: str,
) -> dict[str, Any]:
    """Create a serialized Agent 2 routing result."""

    return {
        "status": status,
        "request_id": "routing_test",
    }


def _create_linguistic_result(
    status: str,
) -> dict[str, Any]:
    """Create a serialized Agent 3 routing result."""

    return {
        "status": status,
        "request_id": "routing_test",
    }


def _create_acoustic_result(
    status: str,
) -> dict[str, Any]:
    """Create a serialized Agent 4 routing result."""

    return {
        "status": status,
        "request_id": "routing_test",
    }


# ================================================================
# Agent 1 routing
# ================================================================


def test_video_success_launches_parallel_branches(
) -> None:
    """Successful Agent 1 output should fan out."""

    state = _create_base_state(
        video_processing_result=(
            _create_video_result(
                "success"
            )
        ),
    )

    route = route_after_video_processing(
        state
    )

    assert route == "launch_parallel_branches"


@pytest.mark.parametrize(
    (
        "field_name",
        "invalid_value",
    ),
    [
        (
            "audio_path",
            None,
        ),
        (
            "audio_path",
            "",
        ),
        (
            "audio_duration_seconds",
            None,
        ),
        (
            "audio_duration_seconds",
            0.0,
        ),
        (
            "audio_duration_seconds",
            -1.0,
        ),
        (
            "audio_sample_rate_hz",
            None,
        ),
        (
            "audio_sample_rate_hz",
            0,
        ),
        (
            "audio_channels",
            None,
        ),
        (
            "audio_channels",
            0,
        ),
    ],
)
def test_video_success_requires_valid_audio_metadata(
    field_name: str,
    invalid_value: object,
) -> None:
    """Agent 1 success must include valid audio metadata."""

    state = _create_base_state(
        video_processing_result=(
            _create_video_result(
                "success"
            )
        ),
    )

    state[field_name] = invalid_value  # type: ignore[literal-required]

    route = route_after_video_processing(
        state
    )

    assert route == "generate_failure_report"


def test_video_retryable_failure_routes_to_retry(
) -> None:
    """Retryable Agent 1 failure should route to retry."""

    state = _create_base_state(
        video_processing_result=(
            _create_video_result(
                "retryable_failure"
            )
        ),
    )

    assert (
        route_after_video_processing(
            state
        )
        == "retry_video_processing"
    )


def test_video_terminal_failure_routes_to_failure(
) -> None:
    """Terminal Agent 1 failure should stop processing."""

    state = _create_base_state(
        video_processing_result=(
            _create_video_result(
                "terminal_failure"
            )
        ),
    )

    assert (
        route_after_video_processing(
            state
        )
        == "generate_failure_report"
    )


@pytest.mark.parametrize(
    "result",
    [
        None,
        [],
        "invalid",
        {},
        {
            "status": "unsupported",
        },
    ],
)
def test_video_invalid_result_routes_to_failure(
    result: object,
) -> None:
    """Invalid Agent 1 output should fail safely."""

    state = _create_base_state()

    state["video_processing_result"] = result  # type: ignore[assignment]

    assert (
        route_after_video_processing(
            state
        )
        == "generate_failure_report"
    )


# ================================================================
# Agent 2 routing
# ================================================================


@pytest.mark.parametrize(
    "status",
    [
        "success",
        "limited",
    ],
)
def test_usable_transcription_routes_to_agent3(
    status: str,
) -> None:
    """Usable transcription should continue to Agent 3."""

    state = _create_base_state(
        transcription_status=status,
        transcription_result=(
            _create_transcription_result(
                status
            )
        ),
        full_transcript=(
            "This is a usable English transcript."
        ),
        transcript_segments=[
            {
                "segment_id": "segment_1",
                "start_seconds": 0.0,
                "end_seconds": 5.0,
                "text": "This is a usable transcript.",
            }
        ],
        english_segment_ids=[
            "segment_1",
        ],
    )

    route = route_after_speech_to_text(
        state
    )

    assert route == "run_linguistic_analysis"


@pytest.mark.parametrize(
    "status",
    [
        "non_english",
        "insufficient_evidence",
    ],
)
def test_controlled_transcription_completes_linguistic_branch(
    status: str,
) -> None:
    """Controlled Agent 2 outcomes should still reach the join."""

    state = _create_base_state(
        transcription_status=status,
        transcription_result=(
            _create_transcription_result(
                status
            )
        ),
    )

    route = route_after_speech_to_text(
        state
    )

    assert route == "complete_linguistic_branch"


@pytest.mark.parametrize(
    (
        "field_name",
        "invalid_value",
    ),
    [
        (
            "full_transcript",
            None,
        ),
        (
            "full_transcript",
            "",
        ),
        (
            "transcript_segments",
            [],
        ),
        (
            "english_segment_ids",
            [],
        ),
    ],
)
def test_usable_transcription_without_required_content_completes_branch(
    field_name: str,
    invalid_value: object,
) -> None:
    """
    Missing usable text should complete the linguistic branch
    without stopping Agent 4.
    """

    state = _create_base_state(
        transcription_status="success",
        transcription_result=(
            _create_transcription_result(
                "success"
            )
        ),
        full_transcript=(
            "Usable English transcript."
        ),
        transcript_segments=[
            {
                "segment_id": "segment_1",
            }
        ],
        english_segment_ids=[
            "segment_1",
        ],
    )

    state[field_name] = invalid_value  # type: ignore[literal-required]

    route = route_after_speech_to_text(
        state
    )

    assert route == "complete_linguistic_branch"


def test_transcription_missing_segment_reference_fails(
) -> None:
    """An unknown English segment ID is a contract error."""

    state = _create_base_state(
        transcription_status="success",
        transcription_result=(
            _create_transcription_result(
                "success"
            )
        ),
        full_transcript="Usable transcript.",
        transcript_segments=[
            {
                "segment_id": "segment_1",
            }
        ],
        english_segment_ids=[
            "missing_segment",
        ],
    )

    assert (
        route_after_speech_to_text(
            state
        )
        == "generate_failure_report"
    )


def test_transcription_retryable_failure_retries_once(
) -> None:
    """First retryable Agent 2 outcome should retry."""

    state = _create_base_state(
        transcription_result=(
            _create_transcription_result(
                "retryable_failure"
            )
        ),
        transcription_attempt_count=0,
    )

    assert (
        route_after_speech_to_text(
            state
        )
        == "retry_speech_to_text"
    )


def test_transcription_retry_exhaustion_fails(
) -> None:
    """Agent 2 should fail after its retry limit."""

    state = _create_base_state(
        transcription_result=(
            _create_transcription_result(
                "retryable_failure"
            )
        ),
        transcription_attempt_count=1,
    )

    assert (
        route_after_speech_to_text(
            state
        )
        == "generate_failure_report"
    )


def test_transcription_terminal_failure_fails(
) -> None:
    """Terminal Agent 2 failure should stop its branch."""

    state = _create_base_state(
        transcription_result=(
            _create_transcription_result(
                "terminal_failure"
            )
        ),
    )

    assert (
        route_after_speech_to_text(
            state
        )
        == "generate_failure_report"
    )


# ================================================================
# Agent 3 routing
# ================================================================


@pytest.mark.parametrize(
    "status",
    [
        "success",
        "limited",
    ],
)
def test_usable_linguistic_result_routes_to_join(
    status: str,
) -> None:
    """Usable Agent 3 output should reach the join."""

    state = _create_base_state(
        linguistic_analysis_status=status,
        linguistic_analysis_result=(
            _create_linguistic_result(
                status
            )
        ),
        linguistic_evidence=[
            {
                "evidence_id": "evidence_1",
            }
        ],
        linguistic_analyzed_segment_ids=[
            "segment_1",
        ],
        linguistic_overall_quality=0.85,
    )

    route = route_after_linguistic_analysis(
        state
    )

    assert route == "wait_at_parallel_join"


def test_usable_linguistic_result_without_evidence_still_routes_to_join(
) -> None:
    """
    Missing linguistic evidence should not block acoustic analysis.
    """

    state = _create_base_state(
        linguistic_analysis_status="limited",
        linguistic_analysis_result=(
            _create_linguistic_result(
                "limited"
            )
        ),
        linguistic_evidence=[],
        linguistic_analyzed_segment_ids=[
            "segment_1",
        ],
        linguistic_overall_quality=0.60,
    )

    assert (
        route_after_linguistic_analysis(
            state
        )
        == "wait_at_parallel_join"
    )


@pytest.mark.parametrize(
    "status",
    [
        "no_useful_indicators",
        "insufficient_evidence",
        "non_english",
    ],
)
def test_controlled_linguistic_result_routes_to_join(
    status: str,
) -> None:
    """Controlled Agent 3 outcomes should reach the join."""

    state = _create_base_state(
        linguistic_analysis_status=status,
        linguistic_analysis_result=(
            _create_linguistic_result(
                status
            )
        ),
    )

    assert (
        route_after_linguistic_analysis(
            state
        )
        == "wait_at_parallel_join"
    )


@pytest.mark.parametrize(
    (
        "analyzed_segment_ids",
        "overall_quality",
    ),
    [
        (
            [],
            0.80,
        ),
        (
            [
                "segment_1",
            ],
            None,
        ),
        (
            [
                "segment_1",
            ],
            -0.10,
        ),
        (
            [
                "segment_1",
            ],
            1.10,
        ),
        (
            [
                "segment_1",
            ],
            float("nan"),
        ),
    ],
)
def test_usable_linguistic_result_requires_valid_contract(
    analyzed_segment_ids: list[str],
    overall_quality: object,
) -> None:
    """Usable Agent 3 output must satisfy its state contract."""

    state = _create_base_state(
        linguistic_analysis_result=(
            _create_linguistic_result(
                "success"
            )
        ),
        linguistic_evidence=[
            {
                "evidence_id": "evidence_1",
            }
        ],
        linguistic_analyzed_segment_ids=(
            analyzed_segment_ids
        ),
        linguistic_overall_quality=overall_quality,
    )

    assert (
        route_after_linguistic_analysis(
            state
        )
        == "generate_failure_report"
    )


def test_linguistic_retryable_failure_retries_once(
) -> None:
    """First retryable Agent 3 outcome should retry."""

    state = _create_base_state(
        linguistic_analysis_result=(
            _create_linguistic_result(
                "retryable_failure"
            )
        ),
        linguistic_analysis_attempt_count=0,
    )

    assert (
        route_after_linguistic_analysis(
            state
        )
        == "retry_linguistic_analysis"
    )


def test_linguistic_retry_exhaustion_fails(
) -> None:
    """Agent 3 should fail after retry exhaustion."""

    state = _create_base_state(
        linguistic_analysis_result=(
            _create_linguistic_result(
                "retryable_failure"
            )
        ),
        linguistic_analysis_attempt_count=1,
    )

    assert (
        route_after_linguistic_analysis(
            state
        )
        == "generate_failure_report"
    )


def test_linguistic_terminal_failure_fails(
) -> None:
    """Terminal Agent 3 failure should stop processing."""

    state = _create_base_state(
        linguistic_analysis_result=(
            _create_linguistic_result(
                "terminal_failure"
            )
        ),
    )

    assert (
        route_after_linguistic_analysis(
            state
        )
        == "generate_failure_report"
    )


# ================================================================
# Agent 4 routing
# ================================================================


@pytest.mark.parametrize(
    "status",
    [
        "success",
        "limited",
    ],
)
def test_usable_acoustic_result_routes_to_join(
    status: str,
) -> None:
    """Usable Agent 4 output should reach the join."""

    state = _create_base_state(
        acoustic_analysis_status=status,
        acoustic_analysis_result=(
            _create_acoustic_result(
                status
            )
        ),
        acoustic_selected_segment_ids=[
            "acoustic_segment_1",
        ],
        acoustic_selected_audio_path=(
            "storage/temp/routing_test/agent4/"
            "selected_speech.wav"
        ),
        acoustic_usable_speech_seconds=30.0,
        acoustic_audio_quality_score=0.90,
        acoustic_reliability_score=0.85,
    )

    assert (
        route_after_acoustic_analysis(
            state
        )
        == "wait_at_parallel_join"
    )


@pytest.mark.parametrize(
    "status",
    [
        "insufficient_evidence",
        "review_required",
    ],
)
def test_controlled_acoustic_result_routes_to_join(
    status: str,
) -> None:
    """Controlled Agent 4 outcomes should reach the join."""

    state = _create_base_state(
        acoustic_analysis_status=status,
        acoustic_analysis_result=(
            _create_acoustic_result(
                status
            )
        ),
    )

    assert (
        route_after_acoustic_analysis(
            state
        )
        == "wait_at_parallel_join"
    )


@pytest.mark.parametrize(
    (
        "field_name",
        "invalid_value",
    ),
    [
        (
            "acoustic_selected_segment_ids",
            [],
        ),
        (
            "acoustic_selected_audio_path",
            None,
        ),
        (
            "acoustic_selected_audio_path",
            "",
        ),
        (
            "acoustic_usable_speech_seconds",
            0.0,
        ),
        (
            "acoustic_usable_speech_seconds",
            None,
        ),
        (
            "acoustic_audio_quality_score",
            None,
        ),
        (
            "acoustic_audio_quality_score",
            -0.1,
        ),
        (
            "acoustic_reliability_score",
            None,
        ),
        (
            "acoustic_reliability_score",
            1.1,
        ),
    ],
)
def test_usable_acoustic_result_requires_valid_contract(
    field_name: str,
    invalid_value: object,
) -> None:
    """Usable Agent 4 output must satisfy its state contract."""

    state = _create_base_state(
        acoustic_analysis_result=(
            _create_acoustic_result(
                "success"
            )
        ),
        acoustic_selected_segment_ids=[
            "acoustic_segment_1",
        ],
        acoustic_selected_audio_path=(
            "storage/temp/routing_test/agent4/"
            "selected_speech.wav"
        ),
        acoustic_usable_speech_seconds=30.0,
        acoustic_audio_quality_score=0.90,
        acoustic_reliability_score=0.85,
    )

    state[field_name] = invalid_value  # type: ignore[literal-required]

    assert (
        route_after_acoustic_analysis(
            state
        )
        == "generate_failure_report"
    )


def test_acoustic_retryable_failure_retries_once(
) -> None:
    """First retryable Agent 4 outcome should retry."""

    state = _create_base_state(
        acoustic_analysis_result=(
            _create_acoustic_result(
                "retryable_failure"
            )
        ),
        acoustic_analysis_attempt_count=0,
    )

    assert (
        route_after_acoustic_analysis(
            state
        )
        == "retry_acoustic_analysis"
    )


def test_acoustic_retry_exhaustion_fails(
) -> None:
    """Agent 4 should fail after retry exhaustion."""

    state = _create_base_state(
        acoustic_analysis_result=(
            _create_acoustic_result(
                "retryable_failure"
            )
        ),
        acoustic_analysis_attempt_count=1,
    )

    assert (
        route_after_acoustic_analysis(
            state
        )
        == "generate_failure_report"
    )


def test_acoustic_terminal_failure_fails(
) -> None:
    """Terminal Agent 4 failure should stop processing."""

    state = _create_base_state(
        acoustic_analysis_result=(
            _create_acoustic_result(
                "terminal_failure"
            )
        ),
    )

    assert (
        route_after_acoustic_analysis(
            state
        )
        == "generate_failure_report"
    )


# ================================================================
# Parallel join routing
# ================================================================


@pytest.mark.parametrize(
    (
        "agent3_complete",
        "agent4_complete",
    ),
    [
        (
            False,
            False,
        ),
        (
            True,
            False,
        ),
        (
            False,
            True,
        ),
    ],
)
def test_join_waits_until_both_branches_complete(
    agent3_complete: bool,
    agent4_complete: bool,
) -> None:
    """The join must wait for both completion flags."""

    state = _create_base_state(
        agent3_branch_complete=(
            agent3_complete
        ),
        agent4_branch_complete=(
            agent4_complete
        ),
    )

    assert (
        route_after_parallel_join(
            state
        )
        == "wait_for_parallel_branches"
    )


@pytest.mark.parametrize(
    (
        "linguistic_status",
        "acoustic_status",
    ),
    [
        (
            "success",
            "success",
        ),
        (
            "limited",
            "success",
        ),
        (
            "no_useful_indicators",
            "success",
        ),
        (
            "insufficient_evidence",
            "success",
        ),
        (
            "non_english",
            "limited",
        ),
        (
            "success",
            "insufficient_evidence",
        ),
        (
            "success",
            "review_required",
        ),
    ],
)
def test_join_continues_for_controlled_branch_outcomes(
    linguistic_status: str,
    acoustic_status: str,
) -> None:
    """Controlled branch outcomes should pass the join router."""

    state = _create_base_state(
        agent3_branch_status="complete",
        agent4_branch_status="complete",
        agent3_branch_complete=True,
        agent4_branch_complete=True,
        linguistic_analysis_status=(
            linguistic_status
        ),
        acoustic_analysis_status=(
            acoustic_status
        ),
        linguistic_error=None,
        acoustic_error=None,
    )

    assert (
        route_after_parallel_join(
            state
        )
        == "continue_to_agent5"
    )


@pytest.mark.parametrize(
    (
        "linguistic_status",
        "acoustic_status",
    ),
    [
        (
            "terminal_failure",
            "success",
        ),
        (
            "retryable_failure",
            "success",
        ),
        (
            "success",
            "terminal_failure",
        ),
        (
            "success",
            "retryable_failure",
        ),
    ],
)
def test_join_rejects_technical_branch_failure(
    linguistic_status: str,
    acoustic_status: str,
) -> None:
    """Technical branch failures should not continue."""

    state = _create_base_state(
        agent3_branch_complete=True,
        agent4_branch_complete=True,
        linguistic_analysis_status=(
            linguistic_status
        ),
        acoustic_analysis_status=(
            acoustic_status
        ),
    )

    assert (
        route_after_parallel_join(
            state
        )
        == "generate_failure_report"
    )


@pytest.mark.parametrize(
    (
        "linguistic_status",
        "acoustic_status",
    ),
    [
        (
            None,
            "success",
        ),
        (
            "",
            "success",
        ),
        (
            "success",
            None,
        ),
        (
            "success",
            "",
        ),
    ],
)
def test_join_requires_both_branch_statuses(
    linguistic_status: object,
    acoustic_status: object,
) -> None:
    """Completed branches must contain branch statuses."""

    state = _create_base_state(
        agent3_branch_complete=True,
        agent4_branch_complete=True,
        linguistic_analysis_status=(
            linguistic_status
        ),
        acoustic_analysis_status=(
            acoustic_status
        ),
    )

    assert (
        route_after_parallel_join(
            state
        )
        == "generate_failure_report"
    )


@pytest.mark.parametrize(
    (
        "linguistic_error",
        "acoustic_error",
    ),
    [
        (
            {
                "error_code": "LINGUISTIC_ERROR",
            },
            None,
        ),
        (
            None,
            {
                "error_code": "ACOUSTIC_ERROR",
            },
        ),
    ],
)
def test_join_rejects_branch_error_with_controlled_status(
    linguistic_error: dict[str, Any] | None,
    acoustic_error: dict[str, Any] | None,
) -> None:
    """Controlled statuses cannot carry branch errors."""

    state = _create_base_state(
        agent3_branch_complete=True,
        agent4_branch_complete=True,
        linguistic_analysis_status="success",
        acoustic_analysis_status="success",
        linguistic_error=linguistic_error,
        acoustic_error=acoustic_error,
    )

    assert (
        route_after_parallel_join(
            state
        )
        == "generate_failure_report"
    )


def test_routing_functions_do_not_mutate_state(
) -> None:
    """Routing must remain deterministic and read-only."""

    state = _create_base_state(
        agent3_branch_complete=True,
        agent4_branch_complete=True,
        linguistic_analysis_status="success",
        acoustic_analysis_status="success",
    )

    original_state = deepcopy(
        state
    )

    route_after_video_processing(
        state
    )

    route_after_speech_to_text(
        state
    )

    route_after_linguistic_analysis(
        state
    )

    route_after_acoustic_analysis(
        state
    )

    route_after_parallel_join(
        state
    )

    assert state == original_state
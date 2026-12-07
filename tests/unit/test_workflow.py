from copy import deepcopy
from typing import Any
from unittest.mock import patch

import pytest

from graph.state import (
    AccentDetectionState,
)
from graph.workflow import (
    ACOUSTIC_ANALYSIS_NODE,
    ACOUSTIC_BRANCH_COMPLETE_NODE,
    LINGUISTIC_ANALYSIS_NODE,
    LINGUISTIC_BRANCH_COMPLETE_NODE,
    PARALLEL_FAN_OUT_NODE,
    PARALLEL_JOIN_NODE,
    SPEECH_TO_TEXT_NODE,
    VIDEO_PROCESSING_NODE,
    build_workflow,
    complete_acoustic_branch_node,
    complete_linguistic_branch_node,
    create_initial_state,
    parallel_fan_out_node,
    parallel_join_node,
    speech_to_text_node,
)


REQUEST_ID = "workflow_unit_test"

VIDEO_URL = (
    "https://example.com/test-video"
)


def _create_base_state(
    **overrides: Any,
) -> AccentDetectionState:
    """Create a valid workflow-test state."""

    state = create_initial_state(
        video_url=VIDEO_URL,
        request_id=REQUEST_ID,
        content_context="interview",
    )

    state.update(
        overrides
    )

    return state


def _create_video_success_update(
) -> dict[str, Any]:
    """Create a controlled successful Agent 1 update."""

    return {
        "current_agent": (
            VIDEO_PROCESSING_NODE
        ),
        "workflow_status": "running",
        "video_processing_status": "success",
        "video_processing_result": {
            "status": "success",
            "request_id": REQUEST_ID,
        },
        "audio_path": (
            "storage/temp/workflow_unit_test/"
            "normalized_audio.wav"
        ),
        "audio_duration_seconds": 120.0,
        "audio_sample_rate_hz": 16_000,
        "audio_channels": 1,
        "audio_codec": "pcm_s16le",
        "audio_file_size_bytes": 1_000,
        "source_type": "url",
        "source_id": "test_source",
        "source_url": VIDEO_URL,
        "agent3_branch_status": "pending",
        "agent4_branch_status": "pending",
        "agent3_branch_complete": False,
        "agent4_branch_complete": False,
        "parallel_join_complete": False,
        "parallel_join_status": None,
        "join_ready": False,
        "joined_evidence_ready": False,
        "latest_error": None,
    }


def _create_transcription_success_update(
) -> dict[str, Any]:
    """Create a controlled successful Agent 2 update."""

    return {
        "transcription_status": "success",
        "transcription_result": {
            "status": "success",
            "request_id": REQUEST_ID,
        },
        "full_transcript": (
            "This is a usable English transcript."
        ),
        "transcript_segments": [
            {
                "segment_id": "segment_1",
                "start_seconds": 0.0,
                "end_seconds": 5.0,
                "duration_seconds": 5.0,
                "text": (
                    "This is a usable English transcript."
                ),
                "language_code": "en",
                "language_confidence": 0.99,
            }
        ],
        "english_segment_ids": [
            "segment_1",
        ],
        "excluded_segment_ids": [],
        "detected_language": "en",
        "language_confidence": 0.99,
        "english_probability": 0.99,
        "code_switching_detected": False,
        "transcription_quality_score": 0.95,
        "transcription_usable_speech_seconds": 5.0,
        "transcription_warnings": [],
        "transcription_limitations": [],
        "linguistic_error": None,
    }


def _create_linguistic_success_update(
) -> dict[str, Any]:
    """Create a controlled successful Agent 3 update."""

    return {
        "linguistic_analysis_status": "success",
        "linguistic_analysis_result": {
            "status": "success",
            "request_id": REQUEST_ID,
        },
        "content_context": "interview",
        "linguistic_candidate_diagnostics": [],
        "linguistic_evidence": [
            {
                "evidence_id": (
                    "linguistic_evidence_1"
                ),
                "evidence_type": "pronunciation",
            }
        ],
        "linguistic_overall_quality": 0.85,
        "linguistic_analyzed_segment_ids": [
            "segment_1",
        ],
        "linguistic_candidate_count": 1,
        "linguistic_verified_candidate_count": 1,
        "linguistic_rejected_candidate_count": 0,
        "linguistic_warnings": [],
        "linguistic_limitations": [],
        "linguistic_error": None,
    }


def _create_acoustic_success_update(
) -> dict[str, Any]:
    """Create a controlled successful Agent 4 update."""

    return {
        "acoustic_analysis_status": "success",
        "acoustic_analysis_result": {
            "status": "success",
            "request_id": REQUEST_ID,
        },
        "acoustic_audio_quality_score": 0.95,
        "acoustic_selected_segments": [
            {
                "segment_id": (
                    "acoustic_segment_1"
                ),
                "start_seconds": 0.0,
                "end_seconds": 30.0,
                "duration_seconds": 30.0,
                "speech_probability": None,
                "selected": True,
                "rejection_reasons": [],
            }
        ],
        "acoustic_selected_segment_ids": [
            "acoustic_segment_1",
        ],
        "acoustic_usable_speech_seconds": 30.0,
        "acoustic_speech_ratio": 0.25,
        "acoustic_selected_audio_path": (
            "storage/temp/workflow_unit_test/"
            "agent4/selected_speech.wav"
        ),
        "acoustic_expected_single_speaker": True,
        "acoustic_speaker_status": (
            "single_speaker"
        ),
        "acoustic_feature_schema_version": (
            "acoustic_features_v1"
        ),
        "acoustic_feature_names": [
            "mfcc_01_mean",
        ],
        "acoustic_feature_values": [
            -450.0,
        ],
        "acoustic_feature_artifact_path": (
            "storage/temp/workflow_unit_test/"
            "agent4/acoustic_features.npz"
        ),
        "acoustic_feature_metadata_path": (
            "storage/temp/workflow_unit_test/"
            "agent4/acoustic_features.json"
        ),
        "acoustic_evidence": [
            {
                "evidence_id": (
                    "acoustic_evidence_1"
                ),
                "evidence_type": "mfcc",
            }
        ],
        "acoustic_reliability_score": 0.90,
        "acoustic_warnings": [],
        "acoustic_limitations": [],
        "acoustic_error": None,
    }


# ================================================================
# Initial state
# ================================================================


def test_create_initial_state_initializes_parallel_fields(
) -> None:
    """Initial state should initialize both parallel branches."""

    state = create_initial_state(
        video_url=VIDEO_URL,
        request_id=REQUEST_ID,
        content_context="interview",
    )

    assert state["request_id"] == REQUEST_ID
    assert state["video_url"] == VIDEO_URL

    assert (
        state["workflow_status"]
        == "pending"
    )

    assert (
        state["current_agent"]
        == VIDEO_PROCESSING_NODE
    )

    assert (
        state["agent3_branch_status"]
        == "pending"
    )

    assert (
        state["agent4_branch_status"]
        == "pending"
    )

    assert (
        state["agent3_branch_complete"]
        is False
    )

    assert (
        state["agent4_branch_complete"]
        is False
    )

    assert (
        state["parallel_join_complete"]
        is False
    )

    assert state["join_ready"] is False

    assert (
        state["joined_evidence_ready"]
        is False
    )

    assert (
        state[
            "transcription_usable_speech_seconds"
        ]
        is None
    )

    assert (
        state[
            "acoustic_usable_speech_seconds"
        ]
        is None
    )

    assert (
        state[
            "acoustic_selected_audio_path"
        ]
        is None
    )


def test_create_initial_state_generates_request_id(
) -> None:
    """Initial state should generate a request ID when omitted."""

    state = create_initial_state(
        video_url=VIDEO_URL,
    )

    assert state["request_id"]

    assert isinstance(
        state["request_id"],
        str,
    )


# ================================================================
# Fan-out node
# ================================================================


def test_parallel_fan_out_node_returns_empty_update(
) -> None:
    """The fan-out node must not write shared state."""

    state = _create_base_state()

    original_state = deepcopy(
        state
    )

    update = parallel_fan_out_node(
        state
    )

    assert update == {}
    assert state == original_state


# ================================================================
# Linguistic branch completion
# ================================================================


def test_complete_linguistic_branch_after_agent3_success(
) -> None:
    """Agent 3 success should mark its branch complete."""

    state = _create_base_state(
        linguistic_analysis_status="success",
        linguistic_analysis_result={
            "status": "success",
            "request_id": REQUEST_ID,
        },
        linguistic_limitations=[],
    )

    update = (
        complete_linguistic_branch_node(
            state
        )
    )

    assert (
        update["agent3_branch_status"]
        == "complete"
    )

    assert (
        update["agent3_branch_complete"]
        is True
    )

    assert (
        update[
            "linguistic_analysis_status"
        ]
        == "success"
    )


@pytest.mark.parametrize(
    (
        "transcription_status",
        "expected_linguistic_status",
    ),
    [
        (
            "non_english",
            "non_english",
        ),
        (
            "insufficient_evidence",
            "insufficient_evidence",
        ),
    ],
)
def test_complete_linguistic_branch_when_agent3_is_skipped(
    transcription_status: str,
    expected_linguistic_status: str,
) -> None:
    """
    Controlled Agent 2 outcomes should complete the branch
    without Agent 3.
    """

    state = _create_base_state(
        transcription_status=(
            transcription_status
        ),
        linguistic_analysis_status=None,
        linguistic_analysis_result=None,
        transcription_limitations=[
            "No usable English transcript.",
        ],
    )

    update = (
        complete_linguistic_branch_node(
            state
        )
    )

    assert (
        update["agent3_branch_complete"]
        is True
    )

    assert (
        update[
            "linguistic_analysis_status"
        ]
        == expected_linguistic_status
    )

    assert any(
        "without Agent 3 evidence"
        in limitation
        for limitation
        in update[
            "linguistic_limitations"
        ]
    )


def test_complete_linguistic_branch_does_not_change_acoustic_flag(
) -> None:
    """Linguistic completion must not write Agent 4 fields."""

    state = _create_base_state(
        linguistic_analysis_status="success",
    )

    update = (
        complete_linguistic_branch_node(
            state
        )
    )

    assert (
        "agent4_branch_complete"
        not in update
    )

    assert (
        "agent4_branch_status"
        not in update
    )


# ================================================================
# Acoustic branch completion
# ================================================================


@pytest.mark.parametrize(
    "status",
    [
        "success",
        "limited",
        "insufficient_evidence",
        "review_required",
    ],
)
def test_complete_acoustic_branch_marks_branch_complete(
    status: str,
) -> None:
    """Controlled Agent 4 results should complete the branch."""

    state = _create_base_state(
        acoustic_analysis_status=status,
        acoustic_analysis_result={
            "status": status,
            "request_id": REQUEST_ID,
        },
    )

    update = (
        complete_acoustic_branch_node(
            state
        )
    )

    assert (
        update["agent4_branch_status"]
        == "complete"
    )

    assert (
        update["agent4_branch_complete"]
        is True
    )

    assert (
        update[
            "acoustic_analysis_status"
        ]
        == status
    )


def test_complete_acoustic_branch_does_not_change_linguistic_flag(
) -> None:
    """Acoustic completion must not write Agent 3 fields."""

    state = _create_base_state(
        acoustic_analysis_status="success",
    )

    update = (
        complete_acoustic_branch_node(
            state
        )
    )

    assert (
        "agent3_branch_complete"
        not in update
    )

    assert (
        "agent3_branch_status"
        not in update
    )


# ================================================================
# Parallel join node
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
def test_parallel_join_waits_for_both_branches(
    agent3_complete: bool,
    agent4_complete: bool,
) -> None:
    """Join should not complete before both branches finish."""

    state = _create_base_state(
        agent3_branch_complete=(
            agent3_complete
        ),
        agent4_branch_complete=(
            agent4_complete
        ),
    )

    update = parallel_join_node(
        state
    )

    assert update["join_ready"] is False

    assert (
        update["parallel_join_complete"]
        is False
    )

    assert (
        update["joined_evidence_ready"]
        is False
    )

    assert (
        update["parallel_join_status"]
        == "running"
    )


def test_parallel_join_success(
) -> None:
    """Successful branches should create a successful join."""

    state = _create_base_state(
        agent3_branch_status="complete",
        agent4_branch_status="complete",
        agent3_branch_complete=True,
        agent4_branch_complete=True,
        linguistic_analysis_status="success",
        acoustic_analysis_status="success",
        linguistic_warnings=[],
        acoustic_warnings=[],
        linguistic_limitations=[],
        acoustic_limitations=[],
        linguistic_error=None,
        acoustic_error=None,
    )

    update = parallel_join_node(
        state
    )

    assert update["join_ready"] is True

    assert (
        update["parallel_join_complete"]
        is True
    )

    assert (
        update["parallel_join_status"]
        == "success"
    )

    assert (
        update["workflow_status"]
        == "success"
    )

    assert (
        update["joined_evidence_ready"]
        is True
    )

    assert (
        update["join_linguistic_status"]
        == "success"
    )

    assert (
        update["join_acoustic_status"]
        == "success"
    )


@pytest.mark.parametrize(
    "linguistic_status",
    [
        "limited",
        "no_useful_indicators",
        "non_english",
        "insufficient_evidence",
    ],
)
def test_parallel_join_allows_acoustic_only_progress(
    linguistic_status: str,
) -> None:
    """
    Controlled linguistic outcomes should allow usable acoustic
    evidence to continue.
    """

    state = _create_base_state(
        agent3_branch_complete=True,
        agent4_branch_complete=True,
        linguistic_analysis_status=(
            linguistic_status
        ),
        acoustic_analysis_status="success",
        linguistic_error=None,
        acoustic_error=None,
    )

    update = parallel_join_node(
        state
    )

    assert update["join_ready"] is True

    assert (
        update["parallel_join_complete"]
        is True
    )

    assert (
        update["parallel_join_status"]
        == "limited"
    )

    assert (
        update["joined_evidence_ready"]
        is True
    )


@pytest.mark.parametrize(
    "acoustic_status",
    [
        "insufficient_evidence",
        "review_required",
    ],
)
def test_parallel_join_blocks_unusable_acoustic_result(
    acoustic_status: str,
) -> None:
    """Agent 5 requires usable selected audio from Agent 4."""

    state = _create_base_state(
        agent3_branch_complete=True,
        agent4_branch_complete=True,
        linguistic_analysis_status="success",
        acoustic_analysis_status=(
            acoustic_status
        ),
        linguistic_error=None,
        acoustic_error=None,
    )

    update = parallel_join_node(
        state
    )

    assert update["join_ready"] is True

    assert (
        update["parallel_join_status"]
        == acoustic_status
    )

    assert (
        update["joined_evidence_ready"]
        is False
    )


def test_parallel_join_combines_branch_diagnostics(
) -> None:
    """Join should combine branch warnings and limitations."""

    state = _create_base_state(
        agent3_branch_complete=True,
        agent4_branch_complete=True,
        linguistic_analysis_status="limited",
        acoustic_analysis_status="limited",
        linguistic_warnings=[
            "Shared warning.",
            "Linguistic warning.",
        ],
        acoustic_warnings=[
            "Shared warning.",
            "Acoustic warning.",
        ],
        linguistic_limitations=[
            "Shared limitation.",
            "Linguistic limitation.",
        ],
        acoustic_limitations=[
            "Shared limitation.",
            "Acoustic limitation.",
        ],
    )

    update = parallel_join_node(
        state
    )

    assert update["join_warnings"] == [
        "Shared warning.",
        "Linguistic warning.",
        "Acoustic warning.",
    ]

    assert update["join_limitations"] == [
        "Shared limitation.",
        "Linguistic limitation.",
        "Acoustic limitation.",
    ]


def test_parallel_join_combines_branch_errors(
) -> None:
    """Technical branch errors should produce a failed join."""

    linguistic_error = {
        "error_code": "LINGUISTIC_FAILURE",
        "message": "Synthetic linguistic failure.",
    }

    state = _create_base_state(
        agent3_branch_complete=True,
        agent4_branch_complete=True,
        linguistic_analysis_status=(
            "terminal_failure"
        ),
        acoustic_analysis_status="success",
        linguistic_error=linguistic_error,
        acoustic_error=None,
    )

    update = parallel_join_node(
        state
    )

    assert (
        update["parallel_join_status"]
        == "terminal_failure"
    )

    assert (
        update["joined_evidence_ready"]
        is False
    )

    assert update["join_errors"] == [
        linguistic_error,
    ]

    assert (
        update["latest_error"]
        == linguistic_error
    )


# ================================================================
# Agent 2 node contract
# ================================================================


def test_speech_to_text_node_uses_branch_specific_speech_duration(
) -> None:
    """Agent 2 should not write Agent 4 speech fields."""

    class ControlledResult:
        status = "success"
        transcript = "Usable English transcript."
        segments: list[Any] = []
        english_segment_ids: list[str] = []
        excluded_segment_ids: list[str] = []
        language_code = "en"
        language_confidence = 0.99
        english_probability = 0.99
        code_switching_detected = False
        quality_score = 0.90
        usable_speech_seconds = 20.0
        warnings: list[str] = []
        limitations: list[str] = []
        error = None

        def model_dump(
            self,
            *,
            mode: str,
        ) -> dict[str, Any]:
            del mode

            return {
                "status": self.status,
                "request_id": REQUEST_ID,
            }

    state = _create_base_state(
        audio_path=(
            "storage/temp/workflow_unit_test/"
            "normalized_audio.wav"
        ),
        audio_duration_seconds=120.0,
    )

    with patch(
        (
            "graph.workflow."
            "run_speech_to_text_agent"
        ),
        return_value=ControlledResult(),
    ):
        update = speech_to_text_node(
            state
        )

    assert (
        update[
            "transcription_usable_speech_seconds"
        ]
        == 20.0
    )

    assert (
        "acoustic_usable_speech_seconds"
        not in update
    )

    assert (
        "usable_speech_seconds"
        not in update
    )

    assert "workflow_status" not in update
    assert "current_agent" not in update
    assert "latest_error" not in update
    assert "errors" not in update


# ================================================================
# Compiled graph structure
# ================================================================


def test_build_workflow_contains_parallel_nodes(
) -> None:
    """Compiled graph should contain fan-out and join nodes."""

    build_workflow.cache_clear()

    graph = build_workflow()

    graph_data = graph.get_graph()

    node_names = set(
        graph_data.nodes
    )

    assert VIDEO_PROCESSING_NODE in (
        node_names
    )

    assert PARALLEL_FAN_OUT_NODE in (
        node_names
    )

    assert SPEECH_TO_TEXT_NODE in (
        node_names
    )

    assert LINGUISTIC_ANALYSIS_NODE in (
        node_names
    )

    assert ACOUSTIC_ANALYSIS_NODE in (
        node_names
    )

    assert (
        LINGUISTIC_BRANCH_COMPLETE_NODE
        in node_names
    )

    assert (
        ACOUSTIC_BRANCH_COMPLETE_NODE
        in node_names
    )

    assert PARALLEL_JOIN_NODE in (
        node_names
    )


def test_workflow_has_no_sequential_agent3_to_agent4_edge(
) -> None:
    """Agent 3 must not route sequentially to Agent 4."""

    build_workflow.cache_clear()

    graph = build_workflow()

    graph_data = graph.get_graph()

    edge_pairs = {
        (
            edge.source,
            edge.target,
        )
        for edge in graph_data.edges
    }

    assert (
        LINGUISTIC_ANALYSIS_NODE,
        ACOUSTIC_ANALYSIS_NODE,
    ) not in edge_pairs

    assert (
        ACOUSTIC_ANALYSIS_NODE,
        LINGUISTIC_ANALYSIS_NODE,
    ) not in edge_pairs


def test_workflow_has_agent1_parallel_fanout(
) -> None:
    """Agent 1 should fan out to Agent 2 and Agent 4."""

    build_workflow.cache_clear()

    graph = build_workflow()

    graph_data = graph.get_graph()

    edge_pairs = {
        (
            edge.source,
            edge.target,
        )
        for edge in graph_data.edges
    }

    assert (
        VIDEO_PROCESSING_NODE,
        PARALLEL_FAN_OUT_NODE,
    ) in edge_pairs

    assert (
        PARALLEL_FAN_OUT_NODE,
        SPEECH_TO_TEXT_NODE,
    ) in edge_pairs

    assert (
        PARALLEL_FAN_OUT_NODE,
        ACOUSTIC_ANALYSIS_NODE,
    ) in edge_pairs

    assert (
        VIDEO_PROCESSING_NODE,
        SPEECH_TO_TEXT_NODE,
    ) not in edge_pairs

    assert (
        VIDEO_PROCESSING_NODE,
        ACOUSTIC_ANALYSIS_NODE,
    ) not in edge_pairs


def test_workflow_has_synchronization_join(
) -> None:
    """Both completion nodes should feed the parallel join."""

    build_workflow.cache_clear()

    graph = build_workflow()

    graph_data = graph.get_graph()

    edge_pairs = {
        (
            edge.source,
            edge.target,
        )
        for edge in graph_data.edges
    }

    assert (
        LINGUISTIC_BRANCH_COMPLETE_NODE,
        PARALLEL_JOIN_NODE,
    ) in edge_pairs

    assert (
        ACOUSTIC_BRANCH_COMPLETE_NODE,
        PARALLEL_JOIN_NODE,
    ) in edge_pairs


def test_workflow_join_routes_to_end_temporarily(
) -> None:
    """Phase 2 should terminate after the parallel join."""

    build_workflow.cache_clear()

    graph = build_workflow()

    graph_data = graph.get_graph()

    join_targets = {
        edge.target
        for edge in graph_data.edges
        if (
            edge.source
            == PARALLEL_JOIN_NODE
        )
    }

    assert "__end__" in join_targets


# ================================================================
# Full mocked graph execution
# ================================================================


def test_parallel_workflow_reaches_join_and_end(
) -> None:
    """
    The graph should run both branches and complete the join.
    """

    execution_order: list[str] = []

    def mocked_video_node(
        state: AccentDetectionState,
    ) -> dict[str, Any]:
        del state

        execution_order.append(
            "video"
        )

        return _create_video_success_update()

    def mocked_transcription_node(
        state: AccentDetectionState,
    ) -> dict[str, Any]:
        del state

        execution_order.append(
            "transcription"
        )

        return (
            _create_transcription_success_update()
        )

    def mocked_linguistic_node(
        state: AccentDetectionState,
    ) -> dict[str, Any]:
        del state

        execution_order.append(
            "linguistic"
        )

        return (
            _create_linguistic_success_update()
        )

    def mocked_acoustic_node(
        state: AccentDetectionState,
    ) -> dict[str, Any]:
        del state

        execution_order.append(
            "acoustic"
        )

        return _create_acoustic_success_update()

    build_workflow.cache_clear()

    with (
        patch(
            "graph.workflow.video_processing_node",
            side_effect=mocked_video_node,
        ),
        patch(
            "graph.workflow.speech_to_text_node",
            side_effect=mocked_transcription_node,
        ),
        patch(
            "graph.workflow.linguistic_analysis_node",
            side_effect=mocked_linguistic_node,
        ),
        patch(
            "graph.workflow.acoustic_analysis_node",
            side_effect=mocked_acoustic_node,
        ),
    ):
        graph = build_workflow()

    try:
        initial_state = (
            create_initial_state(
                video_url=VIDEO_URL,
                request_id=REQUEST_ID,
                content_context="interview",
            )
        )

        final_state = graph.invoke(
            initial_state
        )

    finally:
        build_workflow.cache_clear()

    assert "video" in execution_order
    assert "transcription" in execution_order
    assert "linguistic" in execution_order
    assert "acoustic" in execution_order

    assert (
        execution_order.index(
            "video"
        )
        < execution_order.index(
            "transcription"
        )
    )

    assert (
        execution_order.index(
            "video"
        )
        < execution_order.index(
            "acoustic"
        )
    )

    assert (
        execution_order.index(
            "transcription"
        )
        < execution_order.index(
            "linguistic"
        )
    )

    assert (
        final_state[
            "agent3_branch_complete"
        ]
        is True
    )

    assert (
        final_state[
            "agent4_branch_complete"
        ]
        is True
    )

    assert (
        final_state[
            "parallel_join_complete"
        ]
        is True
    )

    assert (
        final_state["join_ready"]
        is True
    )

    assert (
        final_state[
            "joined_evidence_ready"
        ]
        is True
    )

    assert (
        final_state[
            "parallel_join_status"
        ]
        == "success"
    )

    assert (
        final_state["workflow_status"]
        == "success"
    )

    assert (
        final_state[
            "join_linguistic_status"
        ]
        == "success"
    )

    assert (
        final_state[
            "join_acoustic_status"
        ]
        == "success"
    )


def test_agent2_controlled_outcome_skips_agent3_but_reaches_join(
) -> None:
    """
    A controlled Agent 2 outcome should skip Agent 3 while
    allowing Agent 4 and the join to complete.
    """

    execution_order: list[str] = []

    def mocked_video_node(
        state: AccentDetectionState,
    ) -> dict[str, Any]:
        del state

        execution_order.append(
            "video"
        )

        return _create_video_success_update()

    def mocked_transcription_node(
        state: AccentDetectionState,
    ) -> dict[str, Any]:
        del state

        execution_order.append(
            "transcription"
        )

        return {
            "transcription_status": (
                "non_english"
            ),
            "transcription_result": {
                "status": "non_english",
                "request_id": REQUEST_ID,
            },
            "full_transcript": None,
            "transcript_segments": [],
            "english_segment_ids": [],
            "excluded_segment_ids": [],
            "transcription_warnings": [],
            "transcription_limitations": [
                (
                    "The detected speech is primarily "
                    "non-English."
                )
            ],
            "linguistic_error": None,
        }

    def mocked_linguistic_node(
        state: AccentDetectionState,
    ) -> dict[str, Any]:
        del state

        execution_order.append(
            "linguistic"
        )

        raise AssertionError(
            "Agent 3 must not run for a non-English "
            "Agent 2 result."
        )

    def mocked_acoustic_node(
        state: AccentDetectionState,
    ) -> dict[str, Any]:
        del state

        execution_order.append(
            "acoustic"
        )

        return _create_acoustic_success_update()

    build_workflow.cache_clear()

    with (
        patch(
            "graph.workflow.video_processing_node",
            side_effect=mocked_video_node,
        ),
        patch(
            "graph.workflow.speech_to_text_node",
            side_effect=mocked_transcription_node,
        ),
        patch(
            "graph.workflow.linguistic_analysis_node",
            side_effect=mocked_linguistic_node,
        ),
        patch(
            "graph.workflow.acoustic_analysis_node",
            side_effect=mocked_acoustic_node,
        ),
    ):
        graph = build_workflow()

    try:
        final_state = graph.invoke(
            create_initial_state(
                video_url=VIDEO_URL,
                request_id=REQUEST_ID,
            )
        )

    finally:
        build_workflow.cache_clear()

    assert "video" in execution_order
    assert "transcription" in execution_order
    assert "acoustic" in execution_order
    assert "linguistic" not in execution_order

    assert (
        final_state[
            "agent3_branch_complete"
        ]
        is True
    )

    assert (
        final_state[
            "agent4_branch_complete"
        ]
        is True
    )

    assert (
        final_state[
            "linguistic_analysis_status"
        ]
        == "non_english"
    )

    assert (
        final_state[
            "acoustic_analysis_status"
        ]
        == "success"
    )

    assert (
        final_state[
            "parallel_join_status"
        ]
        == "limited"
    )

    assert (
        final_state[
            "joined_evidence_ready"
        ]
        is True
    )


def test_workflow_nodes_do_not_mutate_input_state(
) -> None:
    """Completion and join nodes should return updates."""

    state = _create_base_state(
        linguistic_analysis_status="success",
        acoustic_analysis_status="success",
        agent3_branch_complete=True,
        agent4_branch_complete=True,
    )

    original_state = deepcopy(
        state
    )

    complete_linguistic_branch_node(
        state
    )

    complete_acoustic_branch_node(
        state
    )

    parallel_fan_out_node(
        state
    )

    parallel_join_node(
        state
    )

    assert state == original_state
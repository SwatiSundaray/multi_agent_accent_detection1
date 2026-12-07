import logging
import math
from typing import Literal

from graph.state import (
    AccentDetectionState,
)


logger = logging.getLogger(__name__)


VideoProcessingRoute = Literal[
    "launch_parallel_branches",
    "retry_video_processing",
    "generate_failure_report",
]


SpeechToTextRoute = Literal[
    "run_linguistic_analysis",
    "complete_linguistic_branch",
    "retry_speech_to_text",
    "generate_failure_report",
]


LinguisticAnalysisRoute = Literal[
    "wait_at_parallel_join",
    "retry_linguistic_analysis",
    "generate_failure_report",
]


AcousticAnalysisRoute = Literal[
    "wait_at_parallel_join",
    "retry_acoustic_analysis",
    "generate_failure_report",
]


ParallelJoinRoute = Literal[
    "wait_for_parallel_branches",
    "continue_to_agent5",
    "generate_failure_report",
]


VIDEO_SUCCESS_STATUSES = {
    "success",
}


TRANSCRIPTION_USABLE_STATUSES = {
    "success",
    "limited",
}


TRANSCRIPTION_CONTROLLED_STATUSES = {
    "non_english",
    "insufficient_evidence",
}


LINGUISTIC_USABLE_STATUSES = {
    "success",
    "limited",
}


LINGUISTIC_CONTROLLED_STATUSES = {
    "no_useful_indicators",
    "insufficient_evidence",
    "non_english",
}


ACOUSTIC_USABLE_STATUSES = {
    "success",
    "limited",
}


ACOUSTIC_CONTROLLED_STATUSES = {
    "insufficient_evidence",
    "review_required",
}


BRANCH_CONTROLLED_STATUSES = {
    "success",
    "limited",
    "no_useful_indicators",
    "non_english",
    "insufficient_evidence",
    "review_required",
}


BRANCH_FAILURE_STATUSES = {
    "retryable_failure",
    "terminal_failure",
}


def _is_valid_positive_number(
    value: object,
) -> bool:
    """Return whether a value is a finite positive number."""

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


def _is_valid_score(
    value: object,
) -> bool:
    """Return whether a value is a finite score from 0 to 1."""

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
        and 0.0 <= float(value) <= 1.0
    )


def _get_result_status(
    *,
    state: AccentDetectionState,
    result_field: str,
    component_name: str,
) -> str | None:
    """Read a status from a serialized branch result."""

    result = state.get(
        result_field,
    )

    if not isinstance(
        result,
        dict,
    ):
        logger.error(
            "%s routing failed because %s is missing "
            "or invalid.",
            component_name,
            result_field,
        )

        return None

    status = result.get(
        "status"
    )

    if not isinstance(
        status,
        str,
    ) or not status.strip():
        logger.error(
            "%s routing failed because its status is "
            "missing or invalid.",
            component_name,
        )

        return None

    return status.strip()


def route_after_video_processing(
    state: AccentDetectionState,
) -> VideoProcessingRoute:
    """
    Determine the next route after Agent 1.

    A successful Agent 1 result launches both downstream
    branches in parallel:

        Agent 1 -> Agent 2 -> Agent 3
        Agent 1 -> Agent 4

    The workflow builds the actual fan-out edges. This router
    only returns the logical route name.
    """

    status = _get_result_status(
        state=state,
        result_field=(
            "video_processing_result"
        ),
        component_name=(
            "Video Processing Agent"
        ),
    )

    if status is None:
        return "generate_failure_report"

    if status in VIDEO_SUCCESS_STATUSES:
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

        if (
            not isinstance(
                audio_path,
                str,
            )
            or not audio_path.strip()
        ):
            logger.error(
                "Agent 1 reported success, but audio_path "
                "is missing or invalid."
            )

            return "generate_failure_report"

        if not _is_valid_positive_number(
            audio_duration_seconds
        ):
            logger.error(
                "Agent 1 reported success, but "
                "audio_duration_seconds is missing or "
                "invalid."
            )

            return "generate_failure_report"

        if not _is_valid_positive_number(
            sample_rate_hz
        ):
            logger.error(
                "Agent 1 reported success, but "
                "audio_sample_rate_hz is missing or "
                "invalid."
            )

            return "generate_failure_report"

        if not _is_valid_positive_number(
            channels
        ):
            logger.error(
                "Agent 1 reported success, but "
                "audio_channels is missing or invalid."
            )

            return "generate_failure_report"

        logger.info(
            "Routing successful Agent 1 output to the "
            "parallel transcription and acoustic branches."
        )

        return "launch_parallel_branches"

    if status == "retryable_failure":
        logger.info(
            "Routing retryable video-processing failure "
            "back to Agent 1."
        )

        return "retry_video_processing"

    if status == "terminal_failure":
        logger.info(
            "Routing terminal video-processing failure "
            "to failure reporting."
        )

        return "generate_failure_report"

    logger.error(
        "Video-processing result contains unsupported "
        "status: %r",
        status,
    )

    return "generate_failure_report"


def route_after_speech_to_text(
    state: AccentDetectionState,
) -> SpeechToTextRoute:
    """
    Determine the next route after Agent 2.

    Usable transcription continues to Agent 3.

    Controlled outcomes complete the linguistic branch without
    running Agent 3. This allows Agent 4 to continue independently
    and allows the join to make the combined workflow decision.

    Retryable and terminal failures remain technical failures.
    """

    status = _get_result_status(
        state=state,
        result_field="transcription_result",
        component_name="Speech-to-Text Agent",
    )

    if status is None:
        return "generate_failure_report"

    if status in TRANSCRIPTION_USABLE_STATUSES:
        transcript = state.get(
            "full_transcript"
        )

        transcript_segments = (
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

        if (
            not isinstance(
                transcript,
                str,
            )
            or not transcript.strip()
        ):
            logger.warning(
                "Agent 2 reported %s but returned no "
                "usable transcript. Completing the "
                "linguistic branch without evidence.",
                status,
            )

            return "complete_linguistic_branch"

        if (
            not isinstance(
                transcript_segments,
                list,
            )
            or not transcript_segments
        ):
            logger.warning(
                "Agent 2 reported %s but returned no "
                "timestamped transcript segments. "
                "Completing the linguistic branch without "
                "evidence.",
                status,
            )

            return "complete_linguistic_branch"

        if (
            not isinstance(
                english_segment_ids,
                list,
            )
            or not english_segment_ids
        ):
            logger.warning(
                "Agent 2 reported %s but selected no "
                "English transcript segments. Completing "
                "the linguistic branch without evidence.",
                status,
            )

            return "complete_linguistic_branch"

        available_segment_ids = {
            segment.get(
                "segment_id"
            )
            for segment in transcript_segments
            if (
                isinstance(
                    segment,
                    dict,
                )
                and isinstance(
                    segment.get(
                        "segment_id"
                    ),
                    str,
                )
                and segment.get(
                    "segment_id"
                )
            )
        }

        missing_segment_ids = [
            segment_id
            for segment_id
            in english_segment_ids
            if segment_id
            not in available_segment_ids
        ]

        if missing_segment_ids:
            logger.error(
                "Agent 2 selected English segment IDs "
                "that do not exist: %s",
                missing_segment_ids,
            )

            return "generate_failure_report"

        logger.info(
            "Routing %s transcription to Agent 3.",
            status,
        )

        return "run_linguistic_analysis"

    if status in TRANSCRIPTION_CONTROLLED_STATUSES:
        logger.info(
            "Agent 2 returned controlled outcome %s. "
            "Completing the linguistic branch and "
            "continuing toward the parallel join.",
            status,
        )

        return "complete_linguistic_branch"

    if status == "retryable_failure":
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
            or attempt_count < 0
        ):
            logger.error(
                "transcription_attempt_count is invalid."
            )

            return "generate_failure_report"

        if attempt_count < 1:
            logger.info(
                "Routing retryable transcription failure "
                "back to Agent 2."
            )

            return "retry_speech_to_text"

        logger.warning(
            "The Agent 2 retry limit has been reached."
        )

        return "generate_failure_report"

    if status == "terminal_failure":
        logger.info(
            "Routing terminal transcription failure to "
            "failure reporting."
        )

        return "generate_failure_report"

    logger.error(
        "Transcription result contains unsupported "
        "status: %r",
        status,
    )

    return "generate_failure_report"


def route_after_linguistic_analysis(
    state: AccentDetectionState,
) -> LinguisticAnalysisRoute:
    """
    Determine the route after Agent 3.

    All controlled Agent 3 outcomes route to the parallel join.
    This includes cases where no useful linguistic indicators are
    available because Agent 5 can still use Agent 4 audio evidence.

    Only technical retryable or terminal failures bypass the join.
    """

    status = _get_result_status(
        state=state,
        result_field=(
            "linguistic_analysis_result"
        ),
        component_name=(
            "Linguistic Analysis Agent"
        ),
    )

    if status is None:
        return "generate_failure_report"

    if status in LINGUISTIC_USABLE_STATUSES:
        evidence = (
            state.get(
                "linguistic_evidence"
            )
            or []
        )

        analyzed_segment_ids = (
            state.get(
                "linguistic_analyzed_segment_ids"
            )
            or []
        )

        overall_quality = state.get(
            "linguistic_overall_quality"
        )

        if (
            not isinstance(
                analyzed_segment_ids,
                list,
            )
            or not analyzed_segment_ids
        ):
            logger.error(
                "Agent 3 reported %s but returned no "
                "analyzed segment IDs.",
                status,
            )

            return "generate_failure_report"

        if not _is_valid_score(
            overall_quality
        ):
            logger.error(
                "Agent 3 reported %s but its quality "
                "score is missing or invalid.",
                status,
            )

            return "generate_failure_report"

        if (
            not isinstance(
                evidence,
                list,
            )
            or not evidence
        ):
            logger.warning(
                "Agent 3 reported %s without accepted "
                "linguistic evidence. Routing the "
                "controlled result to the parallel join.",
                status,
            )

        else:
            logger.info(
                "Routing %s linguistic evidence to the "
                "parallel join.",
                status,
            )

        return "wait_at_parallel_join"

    if status in LINGUISTIC_CONTROLLED_STATUSES:
        logger.info(
            "Agent 3 returned controlled outcome %s. "
            "Routing the branch to the parallel join "
            "without requiring linguistic evidence.",
            status,
        )

        return "wait_at_parallel_join"

    if status == "retryable_failure":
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
            or attempt_count < 0
        ):
            logger.error(
                "linguistic_analysis_attempt_count is "
                "invalid."
            )

            return "generate_failure_report"

        if attempt_count < 1:
            logger.info(
                "Routing retryable Agent 3 failure back "
                "to the Linguistic Analysis Agent."
            )

            return "retry_linguistic_analysis"

        logger.warning(
            "The Agent 3 retry limit has been reached."
        )

        return "generate_failure_report"

    if status == "terminal_failure":
        logger.info(
            "Routing terminal Agent 3 failure to failure "
            "reporting."
        )

        return "generate_failure_report"

    logger.error(
        "Linguistic-analysis result contains unsupported "
        "status: %r",
        status,
    )

    return "generate_failure_report"


def route_after_acoustic_analysis(
    state: AccentDetectionState,
) -> AcousticAnalysisRoute:
    """
    Determine the route after Agent 4.

    Usable and controlled Agent 4 outcomes route to the join.

    Controlled outcomes are not technical failures:
    - insufficient_evidence
    - review_required

    They must reach the join so the combined workflow can produce
    a deterministic final decision.
    """

    status = _get_result_status(
        state=state,
        result_field=(
            "acoustic_analysis_result"
        ),
        component_name=(
            "Acoustic Analysis Agent"
        ),
    )

    if status is None:
        return "generate_failure_report"

    if status in ACOUSTIC_USABLE_STATUSES:
        selected_segment_ids = (
            state.get(
                "acoustic_selected_segment_ids"
            )
            or []
        )

        selected_audio_path = state.get(
            "acoustic_selected_audio_path"
        )

        usable_speech_seconds = state.get(
            "acoustic_usable_speech_seconds"
        )

        audio_quality_score = state.get(
            "acoustic_audio_quality_score"
        )

        reliability_score = state.get(
            "acoustic_reliability_score"
        )

        if (
            not isinstance(
                selected_segment_ids,
                list,
            )
            or not selected_segment_ids
        ):
            logger.error(
                "Agent 4 reported %s but returned no "
                "selected segment IDs.",
                status,
            )

            return "generate_failure_report"

        if (
            not isinstance(
                selected_audio_path,
                str,
            )
            or not selected_audio_path.strip()
        ):
            logger.error(
                "Agent 4 reported %s but did not return "
                "selected_speech.wav.",
                status,
            )

            return "generate_failure_report"

        if not _is_valid_positive_number(
            usable_speech_seconds
        ):
            logger.error(
                "Agent 4 reported %s but its usable "
                "speech duration is missing or invalid.",
                status,
            )

            return "generate_failure_report"

        if not _is_valid_score(
            audio_quality_score
        ):
            logger.error(
                "Agent 4 reported %s but its audio-quality "
                "score is missing or invalid.",
                status,
            )

            return "generate_failure_report"

        if not _is_valid_score(
            reliability_score
        ):
            logger.error(
                "Agent 4 reported %s but its reliability "
                "score is missing or invalid.",
                status,
            )

            return "generate_failure_report"

        logger.info(
            "Routing %s acoustic evidence to the "
            "parallel join.",
            status,
        )

        return "wait_at_parallel_join"

    if status in ACOUSTIC_CONTROLLED_STATUSES:
        logger.info(
            "Agent 4 returned controlled outcome %s. "
            "Routing the branch to the parallel join.",
            status,
        )

        return "wait_at_parallel_join"

    if status == "retryable_failure":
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
            or attempt_count < 0
        ):
            logger.error(
                "acoustic_analysis_attempt_count is "
                "invalid."
            )

            return "generate_failure_report"

        if attempt_count < 1:
            logger.info(
                "Routing retryable Agent 4 failure back "
                "to the Acoustic Analysis Agent."
            )

            return "retry_acoustic_analysis"

        logger.warning(
            "The Agent 4 retry limit has been reached."
        )

        return "generate_failure_report"

    if status == "terminal_failure":
        logger.info(
            "Routing terminal Agent 4 failure to failure "
            "reporting."
        )

        return "generate_failure_report"

    logger.error(
        "Acoustic-analysis result contains unsupported "
        "status: %r",
        status,
    )

    return "generate_failure_report"


def route_after_parallel_join(
    state: AccentDetectionState,
) -> ParallelJoinRoute:
    """
    Route after the Agent 3 and Agent 4 synchronization point.

    During Phase 2, `continue_to_agent5` is mapped to END by the
    workflow. Agent 5 will replace that temporary edge later.
    """

    agent3_complete = state.get(
        "agent3_branch_complete",
        False,
    )

    agent4_complete = state.get(
        "agent4_branch_complete",
        False,
    )

    if not isinstance(
        agent3_complete,
        bool,
    ):
        logger.error(
            "agent3_branch_complete is invalid."
        )

        return "generate_failure_report"

    if not isinstance(
        agent4_complete,
        bool,
    ):
        logger.error(
            "agent4_branch_complete is invalid."
        )

        return "generate_failure_report"

    if (
        not agent3_complete
        or not agent4_complete
    ):
        logger.info(
            "The parallel join is waiting for branch "
            "completion: agent3=%s, agent4=%s.",
            agent3_complete,
            agent4_complete,
        )

        return "wait_for_parallel_branches"

    linguistic_status = state.get(
        "linguistic_analysis_status"
    )

    acoustic_status = state.get(
        "acoustic_analysis_status"
    )

    if (
        not isinstance(
            linguistic_status,
            str,
        )
        or not linguistic_status
    ):
        logger.error(
            "The Agent 3 branch is marked complete but "
            "linguistic_analysis_status is missing."
        )

        return "generate_failure_report"

    if (
        not isinstance(
            acoustic_status,
            str,
        )
        or not acoustic_status
    ):
        logger.error(
            "The Agent 4 branch is marked complete but "
            "acoustic_analysis_status is missing."
        )

        return "generate_failure_report"

    linguistic_error = state.get(
        "linguistic_error"
    )

    acoustic_error = state.get(
        "acoustic_error"
    )

    if linguistic_status in BRANCH_FAILURE_STATUSES:
        logger.error(
            "Agent 3 reached the join with technical "
            "failure status %s.",
            linguistic_status,
        )

        return "generate_failure_report"

    if acoustic_status in BRANCH_FAILURE_STATUSES:
        logger.error(
            "Agent 4 reached the join with technical "
            "failure status %s.",
            acoustic_status,
        )

        return "generate_failure_report"

    if linguistic_error is not None:
        logger.error(
            "Agent 3 reached the join with a branch "
            "error despite a controlled status."
        )

        return "generate_failure_report"

    if acoustic_error is not None:
        logger.error(
            "Agent 4 reached the join with a branch "
            "error despite a controlled status."
        )

        return "generate_failure_report"

    if (
        linguistic_status
        not in BRANCH_CONTROLLED_STATUSES
    ):
        logger.error(
            "Unsupported Agent 3 join status: %r",
            linguistic_status,
        )

        return "generate_failure_report"

    if (
        acoustic_status
        not in BRANCH_CONTROLLED_STATUSES
    ):
        logger.error(
            "Unsupported Agent 4 join status: %r",
            acoustic_status,
        )

        return "generate_failure_report"

    logger.info(
        "Both parallel branches completed. Linguistic "
        "status=%s; acoustic status=%s.",
        linguistic_status,
        acoustic_status,
    )

    return "continue_to_agent5"
from typing import (
    Any,
    Literal,
    TypedDict,
)


WorkflowStatus = Literal[
    "pending",
    "running",
    "success",
    "limited",
    "no_useful_indicators",
    "non_english",
    "insufficient_evidence",
    "review_required",
    "retryable_failure",
    "terminal_failure",
]


BranchCompletionStatus = Literal[
    "pending",
    "complete",
]


SpeakerStatus = Literal[
    "single_speaker",
    "multiple_speakers",
    "uncertain",
]


class AccentDetectionState(
    TypedDict,
    total=False,
):
    """
    Shared LangGraph state for the accent-detection workflow.

    Parallel structure:

        Agent 1
           |
           +---- Agent 2 ---- Agent 3 ----+
           |                              |
           +----------- Agent 4 ----------+
                                          |
                                         Join

    Agent 3 and Agent 4 write only to their own branch-specific
    state fields. The join node reads both results after both
    branch-completion flags are true.

    Shared workflow fields such as workflow_status, current_agent,
    latest_error, warnings, and limitations must not be written
    concurrently by Agent 3 and Agent 4.
    """

    # =========================================================
    # Workflow request
    # =========================================================

    request_id: str
    video_url: str

    # =========================================================
    # Shared workflow control
    # =========================================================

    current_agent: str
    workflow_status: WorkflowStatus

    # Set by the graph initialization or Agent 1 node.
    agent3_branch_status: BranchCompletionStatus
    agent4_branch_status: BranchCompletionStatus

    # Boolean completion flags used by join routing.
    agent3_branch_complete: bool
    agent4_branch_complete: bool

    # Set only by the join node after both branches finish.
    parallel_join_complete: bool

    # Indicates whether the workflow may continue beyond the join.
    parallel_join_status: WorkflowStatus | None

    # =========================================================
    # Agent 1: Video Processing Agent
    # =========================================================

    video_processing_result: (
        dict[str, Any] | None
    )

    video_processing_status: str | None

    # Validated normalized audio passed to both branches.
    audio_path: str | None
    audio_duration_seconds: float | None
    audio_sample_rate_hz: int | None
    audio_channels: int | None
    audio_codec: str | None
    audio_file_size_bytes: int | None

    # Source metadata.
    source_type: str | None
    source_id: str | None
    source_url: str | None

    # Agent 1 retry and diagnostic information.
    video_processing_attempt_count: int
    video_processing_warnings: list[str]
    video_processing_limitations: list[str]

    # =========================================================
    # Agent 2: Speech-to-Text Agent
    #
    # Agent 2 belongs to the linguistic branch:
    # Agent 1 -> Agent 2 -> Agent 3.
    # =========================================================

    transcription_result: (
        dict[str, Any] | None
    )

    transcription_status: str | None

    # Transcript content.
    full_transcript: str | None

    transcript_segments: list[
        dict[str, Any]
    ]

    # Segments selected for Agent 3.
    english_segment_ids: list[str]
    excluded_segment_ids: list[str]

    # Language information.
    detected_language: str | None
    language_confidence: float | None
    english_probability: float | None
    code_switching_detected: bool | None

    # Transcript-quality information.
    transcription_quality_score: (
        float | None
    )

    transcription_usable_speech_seconds: (
        float | None
    )

    # Agent 2 retry tracking.
    transcription_attempt_count: int

    # Agent 2 diagnostics.
    transcription_warnings: list[str]
    transcription_limitations: list[str]

    # =========================================================
    # Agent 3: Linguistic Analysis Agent
    #
    # Only the Agent 3 node should write these fields.
    # =========================================================

    # Agent 3 input context.
    content_context: str

    # Complete serialized Agent 3 result.
    linguistic_analysis_result: (
        dict[str, Any] | None
    )

    linguistic_analysis_status: str | None

    # Candidate-level processing diagnostics.
    linguistic_candidate_diagnostics: list[
        dict[str, Any]
    ]

    # Accepted supporting linguistic evidence.
    linguistic_evidence: list[
        dict[str, Any]
    ]

    linguistic_overall_quality: float | None

    # Agent 3 processing information.
    linguistic_analyzed_segment_ids: list[str]
    linguistic_candidate_count: int
    linguistic_verified_candidate_count: int
    linguistic_rejected_candidate_count: int

    # Agent 3 retry tracking.
    linguistic_analysis_attempt_count: int

    # Agent 3 branch-specific diagnostics.
    linguistic_warnings: list[str]
    linguistic_limitations: list[str]

    # Agent 3 branch-specific error.
    linguistic_error: dict[str, Any] | None

    # =========================================================
    # Agent 4: Acoustic Analysis Agent
    #
    # Only the Agent 4 node should write these fields.
    # =========================================================

    # Complete serialized Agent 4 result.
    acoustic_analysis_result: (
        dict[str, Any] | None
    )

    acoustic_analysis_status: str | None

    # Audio-quality output.
    acoustic_audio_quality_score: float | None

    # VAD speech-selection output.
    acoustic_selected_segments: list[
        dict[str, Any]
    ]

    acoustic_selected_segment_ids: list[str]

    acoustic_usable_speech_seconds: (
        float | None
    )

    acoustic_speech_ratio: float | None

    # Speech-only WAV created for Gemini-based Agent 5.
    acoustic_selected_audio_path: str | None

    # Speaker policy.
    acoustic_expected_single_speaker: bool

    acoustic_speaker_status: SpeakerStatus

    # Acoustic feature output.
    acoustic_feature_schema_version: (
        str | None
    )

    acoustic_feature_names: list[str]
    acoustic_feature_values: list[float]

    acoustic_feature_artifact_path: (
        str | None
    )

    acoustic_feature_metadata_path: (
        str | None
    )

    # Validated acoustic evidence.
    acoustic_evidence: list[
        dict[str, Any]
    ]

    acoustic_reliability_score: float | None

    # Agent 4 retry tracking.
    acoustic_analysis_attempt_count: int

    # Agent 4 branch-specific diagnostics.
    acoustic_warnings: list[str]
    acoustic_limitations: list[str]

    # Agent 4 branch-specific error.
    acoustic_error: dict[str, Any] | None

    # =========================================================
    # Parallel join output
    #
    # Only the join node should write these fields.
    # =========================================================

    join_ready: bool

    join_warnings: list[str]
    join_limitations: list[str]
    join_errors: list[
        dict[str, Any]
    ]

    # These fields indicate which branch outcomes reached the join.
    join_linguistic_status: str | None
    join_acoustic_status: str | None

    # Temporary field for Phase 2 testing. Agent 5 will eventually
    # consume the joined linguistic and acoustic branch results.
    joined_evidence_ready: bool

    # =========================================================
    # Controlled workflow errors
    #
    # These are workflow-level fields. Parallel branch nodes must
    # not write them directly. Branch nodes write linguistic_error
    # or acoustic_error, and the join node combines them.
    # =========================================================

    errors: list[
        dict[str, Any]
    ]

    latest_error: dict[str, Any] | None
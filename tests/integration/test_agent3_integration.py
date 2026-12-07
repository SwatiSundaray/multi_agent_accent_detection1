import json
import subprocess
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TypeVar
from uuid import uuid4

import pytest

from agents.linguistic_analysis_agent import (
    run_linguistic_analysis_agent,
)
from agents.speech_to_text_agent import (
    run_speech_to_text_agent,
)
from config.settings import get_settings
from models.linguistic_models import (
    LinguisticAnalysisRequest,
    LinguisticCandidateRequest,
    SpacyVerificationRequest,
)
from models.transcription_models import (
    SpeechToTextRequest,
)
from tools.linguistic.gemini_candidate_tool import (
    extract_linguistic_candidates,
)
from tools.linguistic.spacy_evidence_verification_tool import (
    verify_linguistic_evidence,
)


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)

TEMP_STORAGE_ROOT = (
    PROJECT_ROOT
    / "storage"
    / "temp"
)

INTEGRATION_AUDIO_PATH = (
    TEMP_STORAGE_ROOT
    / "integration_83ce8825c2744acab4e515e9cda7979e"
    / "normalized_audio.wav"
)


ResultType = TypeVar("ResultType")


def _run_retryable_tool(
    *,
    operation: Callable[[], ResultType],
    maximum_attempts: int = 2,
    retry_delay_seconds: float = 3.0,
) -> ResultType:
    """Retry a tool when it returns retryable_failure."""

    last_result: ResultType | None = None

    for attempt in range(
        1,
        maximum_attempts + 1,
    ):
        result = operation()
        last_result = result

        status = getattr(
            result,
            "status",
            None,
        )

        if status != "retryable_failure":
            return result

        if attempt < maximum_attempts:
            print(
                "\nTemporary tool failure. "
                f"Retrying attempt {attempt + 1} "
                f"of {maximum_attempts}..."
            )

            time.sleep(
                retry_delay_seconds
            )

    if last_result is None:
        raise RuntimeError(
            "The retryable operation produced no result."
        )

    return last_result


def _find_latest_audio() -> Path:
    """Return the specifically configured integration WAV file."""

    audio_path = INTEGRATION_AUDIO_PATH

    if not audio_path.exists():
        pytest.fail(
            "The configured normalized audio file does "
            f"not exist: {audio_path.resolve()}"
        )

    if not audio_path.is_file():
        pytest.fail(
            "The configured normalized audio path is "
            f"not a file: {audio_path.resolve()}"
        )

    if audio_path.suffix.lower() != ".wav":
        pytest.fail(
            "The configured integration audio must be "
            f"a WAV file: {audio_path.resolve()}"
        )

    if audio_path.stat().st_size <= 0:
        pytest.fail(
            "The configured normalized audio file is "
            f"empty: {audio_path.resolve()}"
        )

    return audio_path


def _get_audio_duration(
    audio_path: Path,
) -> float:
    """Read the real audio duration using ffprobe."""

    settings = get_settings()

    try:
        process = subprocess.run(
            [
                settings.ffprobe_executable,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            check=True,
            shell=False,
            timeout=settings.probe_timeout_seconds,
        )

    except FileNotFoundError as exc:
        pytest.fail(
            "ffprobe was not found. Confirm that FFmpeg "
            f"is available in PATH: {exc}"
        )

    except subprocess.TimeoutExpired as exc:
        pytest.fail(
            "ffprobe timed out while reading audio "
            f"duration: {exc}"
        )

    except subprocess.CalledProcessError as exc:
        pytest.fail(
            "ffprobe could not inspect the normalized "
            "audio.\n"
            f"stderr: {exc.stderr}"
        )

    try:
        output = json.loads(
            process.stdout
        )

        duration_seconds = float(
            output["format"]["duration"]
        )

    except (
        KeyError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        pytest.fail(
            "ffprobe returned an invalid duration "
            f"response: {exc}\n"
            f"Output: {process.stdout}"
        )

    if duration_seconds <= 0:
        pytest.fail(
            "ffprobe returned a non-positive audio "
            f"duration: {duration_seconds}"
        )

    return duration_seconds


def _create_output_directory() -> Path:
    """Create a dedicated directory for this integration run."""

    run_id = (
        datetime.now()
        .strftime("%Y%m%d_%H%M%S")
    )

    output_directory = (
        TEMP_STORAGE_ROOT
        / (
            "agent3_integration_"
            f"{run_id}_{uuid4().hex[:8]}"
        )
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    return output_directory


def _write_json(
    *,
    output_path: Path,
    data: dict,
) -> None:
    """Write formatted UTF-8 JSON output."""

    output_path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )


@pytest.mark.integration
def test_real_linguistic_analysis_agent() -> None:
    """
    Run real Agent 2 and Agent 3 processing.

    External operations:
    - Gemini transcription
    - Gemini linguistic candidate extraction
    - Gemini grounded source verification

    Local operation:
    - spaCy transcript verification

    The test writes Agent 2, candidate extraction,
    spaCy verification, and Agent 3 results to JSON.
    """

    audio_path = _find_latest_audio()

    audio_duration_seconds = (
        _get_audio_duration(
            audio_path
        )
    )

    output_directory = (
        _create_output_directory()
    )

    request_id = (
        f"agent3_integration_{uuid4().hex}"
    )

    print(
        "\nSelected normalized audio:"
    )
    print(
        audio_path.resolve()
    )

    print(
        "\nActual audio duration:"
    )
    print(
        f"{audio_duration_seconds:.3f} seconds"
    )

    print(
        "\nIntegration output directory:"
    )
    print(
        output_directory.resolve()
    )

    # ---------------------------------------------------------
    # Run Agent 2
    # ---------------------------------------------------------

    transcription_request = (
        SpeechToTextRequest(
            request_id=request_id,
            audio_path=audio_path,
            audio_duration_seconds=(
                audio_duration_seconds
            ),
            expected_language="en",
        )
    )

    transcription_result = (
        run_speech_to_text_agent(
            transcription_request
        )
    )

    agent2_output_path = (
        output_directory
        / "agent2_transcription_result.json"
    )

    _write_json(
        output_path=agent2_output_path,
        data=transcription_result.model_dump(
            mode="json"
        ),
    )

    print(
        "\nAgent 2 status:"
    )
    print(
        transcription_result.status
    )

    print(
        "\nAgent 2 JSON output:"
    )
    print(
        agent2_output_path.resolve()
    )

    if transcription_result.status not in {
        "success",
        "limited",
    }:
        error_data = (
            transcription_result
            .error
            .model_dump(mode="json")
            if transcription_result.error
            is not None
            else None
        )

        pytest.fail(
            "Agent 2 did not return a transcript usable "
            "by Agent 3.\n"
            f"Status: {transcription_result.status}\n"
            f"Error: {error_data}\n"
            f"Warnings: "
            f"{transcription_result.warnings}\n"
            f"Limitations: "
            f"{transcription_result.limitations}\n"
            f"JSON output: {agent2_output_path}"
        )

    if not transcription_result.transcript.strip():
        pytest.fail(
            "Agent 2 returned an empty transcript.\n"
            f"JSON output: {agent2_output_path}"
        )

    if not transcription_result.segments:
        pytest.fail(
            "Agent 2 returned no timestamped segments.\n"
            f"JSON output: {agent2_output_path}"
        )

    if not transcription_result.english_segment_ids:
        pytest.fail(
            "Agent 2 returned no eligible English segment "
            "IDs for Agent 3.\n"
            f"JSON output: {agent2_output_path}"
        )

    # ---------------------------------------------------------
    # Prepare Agent 3 input
    # ---------------------------------------------------------

    linguistic_request = (
        LinguisticAnalysisRequest(
            request_id=request_id,
            transcript=(
                transcription_result.transcript
            ),
            segments=(
                transcription_result.segments
            ),
            english_segment_ids=(
                transcription_result
                .english_segment_ids
            ),
            transcription_status=(
                transcription_result.status
            ),
            transcription_quality_score=(
                transcription_result
                .quality_score
            ),
            content_context="unknown",
            transcription_warnings=(
                transcription_result.warnings
            ),
            transcription_limitations=(
                transcription_result.limitations
            ),
        )
    )

    eligible_segment_ids = set(
        transcription_result
        .english_segment_ids
    )

    eligible_segments = [
        segment
        for segment
        in transcription_result.segments
        if segment.segment_id
        in eligible_segment_ids
    ]

    # ---------------------------------------------------------
    # Diagnostic Gemini candidate extraction
    # ---------------------------------------------------------

    candidate_result = _run_retryable_tool(
        operation=lambda: (
            extract_linguistic_candidates(
                LinguisticCandidateRequest(
                    request_id=request_id,
                    segments=eligible_segments,
                    content_context="unknown",
                    maximum_candidates=20,
                )
            )
        ),
        maximum_attempts=2,
        retry_delay_seconds=3.0,
    )

    candidate_output_path = (
        output_directory
        / "agent3_candidate_extraction_result.json"
    )

    _write_json(
        output_path=candidate_output_path,
        data=candidate_result.model_dump(
            mode="json"
        ),
    )

    print(
        "\nGemini candidate extraction status:"
    )
    print(
        candidate_result.status
    )

    print(
        "\nGemini candidate extraction JSON:"
    )
    print(
        candidate_output_path.resolve()
    )

    spacy_output_path: Path | None = None

    if candidate_result.status == "success":
        spacy_result = (
            verify_linguistic_evidence(
                SpacyVerificationRequest(
                    candidates=(
                        candidate_result.candidates
                    ),
                    segments=eligible_segments,
                )
            )
        )

        spacy_output_path = (
            output_directory
            / "agent3_spacy_verification_result.json"
        )

        _write_json(
            output_path=spacy_output_path,
            data=spacy_result.model_dump(
                mode="json"
            ),
        )

        print(
            "\nspaCy verification status:"
        )
        print(
            spacy_result.status
        )

        print(
            "\nspaCy verification JSON:"
        )
        print(
            spacy_output_path.resolve()
        )

    else:
        print(
            "\nspaCy verification skipped because "
            "Gemini candidate extraction did not "
            "succeed."
        )

        if candidate_result.error is not None:
            print(
                "\nCandidate extraction error:"
            )

            print(
                candidate_result.error.model_dump_json(
                    indent=2
                )
            )

    # ---------------------------------------------------------
    # Run complete Agent 3
    # ---------------------------------------------------------

    linguistic_result = (
        run_linguistic_analysis_agent(
            linguistic_request
        )
    )

    agent3_output_path = (
        output_directory
        / "agent3_linguistic_analysis_result.json"
    )

    _write_json(
        output_path=agent3_output_path,
        data=linguistic_result.model_dump(
            mode="json"
        ),
    )

    print(
        "\nAgent 3 status:"
    )
    print(
        linguistic_result.status
    )

    print(
        "\nDetected content context:"
    )
    print(
        linguistic_result.content_context
    )

    print(
        "\nCandidate count:"
    )
    print(
        linguistic_result.candidate_count
    )

    print(
        "\nVerified candidate count:"
    )
    print(
        linguistic_result
        .verified_candidate_count
    )

    print(
        "\nAccepted linguistic evidence count:"
    )
    print(
        len(
            linguistic_result.evidence
        )
    )

    print(
        "\nAgent 3 overall quality:"
    )
    print(
        linguistic_result.overall_quality
    )

    print(
        "\nAgent 3 JSON output:"
    )
    print(
        agent3_output_path.resolve()
    )

    # Display candidate-level diagnostics.
    for diagnostic in (
        linguistic_result
        .candidate_diagnostics
    ):
        print(
            "\nCandidate diagnostic:"
        )

        print(
            diagnostic.model_dump_json(
                indent=2
            )
        )

    # Display accepted evidence without printing
    # the complete transcript.
    for evidence in linguistic_result.evidence:
        print(
            "\nAccepted evidence:"
        )

        print(
            json.dumps(
                {
                    "evidence_id": (
                        evidence.evidence_id
                    ),
                    "evidence_type": (
                        evidence.evidence_type
                    ),
                    "transcript_text": (
                        evidence.transcript_text
                    ),
                    "segment_id": (
                        evidence.segment_id
                    ),
                    "start_seconds": (
                        evidence.start_seconds
                    ),
                    "end_seconds": (
                        evidence.end_seconds
                    ),
                    "supported_varieties": (
                        evidence
                        .supported_varieties
                    ),
                    "reliability": (
                        evidence.reliability
                    ),
                    "ambiguity_level": (
                        evidence.ambiguity_level
                    ),
                },
                indent=2,
                ensure_ascii=False,
            )
        )

    accepted_statuses = {
        "success",
        "limited",
        "no_useful_indicators",
    }

    if (
        linguistic_result.status
        not in accepted_statuses
    ):
        error_data = (
            linguistic_result
            .error
            .model_dump(mode="json")
            if linguistic_result.error
            is not None
            else None
        )

        pytest.fail(
            "Real Agent 3 integration failed.\n"
            f"Status: {linguistic_result.status}\n"
            f"Error: {error_data}\n"
            f"Warnings: "
            f"{linguistic_result.warnings}\n"
            f"Limitations: "
            f"{linguistic_result.limitations}\n"
            f"Agent 3 JSON: {agent3_output_path}"
        )

    assert (
        linguistic_result.request_id
        == request_id
    )

    assert (
        linguistic_result.candidate_count
        >= linguistic_result
        .verified_candidate_count
    )

    assert (
        linguistic_result.candidate_count
        >= linguistic_result
        .rejected_candidate_count
    )

    assert (
        0.0
        <= linguistic_result.overall_quality
        <= 1.0
    )

    if linguistic_result.status == "success":
        assert linguistic_result.evidence

    if (
        linguistic_result.status == "limited"
        and linguistic_result.evidence
    ):
        assert linguistic_result.evidence

    for evidence in linguistic_result.evidence:
        assert (
            evidence.end_seconds
            > evidence.start_seconds
        )

        assert (
            0.0
            <= evidence.reliability
            <= 0.40
        )

        assert evidence.sources
        assert evidence.supported_varieties

    if (
        linguistic_result.status
        == "no_useful_indicators"
    ):
        assert (
            linguistic_result.evidence
            == []
        )

        assert linguistic_result.limitations

    print(
        "\nIntegration test completed successfully."
    )

    print(
        "\nSaved files:"
    )

    print(
        f"1. {agent2_output_path.resolve()}"
    )

    print(
        f"2. {candidate_output_path.resolve()}"
    )

    if spacy_output_path is not None:
        print(
            f"3. {spacy_output_path.resolve()}"
        )

    print(
        f"4. {agent3_output_path.resolve()}"
    )
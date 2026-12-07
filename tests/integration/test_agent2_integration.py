from pathlib import Path

import pytest
import json
import subprocess
from agents.speech_to_text_agent import (
    run_speech_to_text_agent,
)
from config.settings import get_settings
from models.transcription_models import (
    SpeechToTextRequest,
)


TEMP_ROOT = Path("storage/temp")


def _find_latest_audio() -> Path:
    """Return the newest Agent 1 normalized WAV file."""

    audio_files = list(
        TEMP_ROOT.glob(
            "**/normalized_audio.wav"
        )
    )

    if not audio_files:
        pytest.skip(
            "No normalized_audio.wav file was found under "
            "storage/temp. Run Agent 1 with cleanup disabled."
        )

    return max(
        audio_files,
        key=lambda path: path.stat().st_mtime,
    )
def _get_audio_duration(
    audio_path: Path,
) -> float:
    """Read the actual WAV duration using ffprobe."""

    process = subprocess.run(
        [
            "ffprobe",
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
    )

    output = json.loads(process.stdout)

    duration_seconds = float(
        output["format"]["duration"]
    )

    if duration_seconds <= 0:
        raise ValueError(
            "ffprobe returned an invalid audio duration."
        )

    return duration_seconds

@pytest.mark.integration
def test_real_speech_to_text_agent() -> None:
    """
    Run Agent 2 against a real normalized Agent 1 audio file.

    This test performs a real Gemini upload and transcription.
    """

    settings = get_settings()
    audio_path = _find_latest_audio()

    print(
        f"\nUsing audio: {audio_path.resolve()}"
    )

    # Agent 1 already validated the duration. For this
    # temporary standalone Agent 2 test, obtain it from
    # ffprobe or use the known Agent 1 result.
    #
    # Replace this with the actual duration of your retained
    # Agent 1 audio if it differs.
    audio_duration_seconds = _get_audio_duration(audio_path)
    print(
    f"Actual audio duration: "
    f"{audio_duration_seconds:.3f} seconds"
)
    request = SpeechToTextRequest(
        request_id="agent2_integration_test",
        audio_path=audio_path,
        audio_duration_seconds=(
            audio_duration_seconds
        ),
        expected_language="en",
    )

    result = run_speech_to_text_agent(
        request
    )

    print(
        "\nAgent 2 result:"
    )
    print(
        result.model_dump_json(
            indent=2
        )
    )

    if result.status not in {
        "success",
        "limited",
    }:
        error_data = (
            result.error.model_dump(mode="json")
            if result.error is not None
            else None
        )

        pytest.fail(
            "Real Agent 2 integration failed.\n"
            f"Status: {result.status}\n"
            f"Error: {error_data}\n"
            f"Warnings: {result.warnings}\n"
            f"Limitations: {result.limitations}"
        )

    assert result.provider == "gemini"
    assert result.model_name == (
        settings.gemini_transcription_model
    )

    assert result.transcript.strip()
    assert result.segments

    assert result.language_code is not None
    assert result.language_code == "en"

    assert result.usable_speech_seconds >= (
        settings.minimum_usable_speech_seconds
    )

    assert 0.0 <= result.quality_score <= 1.0

    assert result.english_segment_ids

    segment_ids = {
        segment.segment_id
        for segment in result.segments
    }

    assert set(
        result.english_segment_ids
    ).issubset(segment_ids)

    assert set(
        result.excluded_segment_ids
    ).issubset(segment_ids)

    assert not (
        set(result.english_segment_ids)
        & set(result.excluded_segment_ids)
    )

    previous_segment_end = 0.0

    for segment in result.segments:
        assert segment.text.strip()
        assert segment.start_seconds >= 0
        assert (
            segment.end_seconds
            > segment.start_seconds
        )

        assert (
            segment.start_seconds
            >= previous_segment_end - 0.05
        )

        # Use the actual audio duration from the request.
        assert (
            segment.end_seconds
            <= audio_duration_seconds + 0.05
        )

        previous_segment_end = (
            segment.end_seconds
        )

        previous_word_end = (
            segment.start_seconds
        )

        for word in segment.words:
            assert word.text.strip()

            assert (
                word.start_seconds
                >= segment.start_seconds - 0.05
            )

            assert (
                word.end_seconds
                <= segment.end_seconds + 0.05
            )

            assert (
                word.end_seconds
                > word.start_seconds
            )

            assert (
                word.start_seconds
                >= previous_word_end - 0.05
            )

            previous_word_end = (
                word.end_seconds
            )

    assert result.error is None
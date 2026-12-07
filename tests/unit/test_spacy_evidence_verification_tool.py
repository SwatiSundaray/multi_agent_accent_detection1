from types import SimpleNamespace

import pytest
import spacy

from models.linguistic_models import (
    LinguisticCandidate,
    SpacyVerificationRequest,
)
from models.transcription_models import (
    TranscriptSegment,
    TranscriptWord,
)
from tools.linguistic import (
    spacy_evidence_verification_tool,
)


SPACY_MODEL_NAME = "en_core_web_sm"


def _configure_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provide controlled spaCy settings."""

    fake_settings = SimpleNamespace(
        spacy_model_name=SPACY_MODEL_NAME,
    )

    monkeypatch.setattr(
        spacy_evidence_verification_tool,
        "get_settings",
        lambda: fake_settings,
    )


def _configure_spacy_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provide the installed English spaCy model."""

    nlp = spacy.load(
        SPACY_MODEL_NAME
    )

    monkeypatch.setattr(
        spacy_evidence_verification_tool,
        "_load_spacy_model",
        lambda: nlp,
    )


def _create_word(
    *,
    segment_id: str,
    word_index: int,
    text: str,
    start_seconds: float,
    end_seconds: float,
) -> TranscriptWord:
    """Create one timestamped transcript word."""

    return TranscriptWord(
        word_id=(
            f"{segment_id}_word_{word_index}"
        ),
        text=text,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        language_code="en",
        speaker_label=None,
        confidence=None,
    )


def _create_segment(
    *,
    segment_id: str = "segment_1",
    text: str = (
        "You know, our menu has new entries."
    ),
    start_seconds: float = 10.0,
    word_texts: list[str] | None = None,
) -> TranscriptSegment:
    """Create one transcript segment with timestamps."""

    provided_words = (
        word_texts
        if word_texts is not None
        else [
            "You",
            "know,",
            "our",
            "menu",
            "has",
            "new",
            "entries.",
        ]
    )

    words: list[TranscriptWord] = []

    current_start = start_seconds

    for word_index, word_text in enumerate(
        provided_words,
        start=1,
    ):
        current_end = (
            current_start + 0.3
        )

        words.append(
            _create_word(
                segment_id=segment_id,
                word_index=word_index,
                text=word_text,
                start_seconds=current_start,
                end_seconds=current_end,
            )
        )

        current_start = current_end

    return TranscriptSegment(
        segment_id=segment_id,
        start_seconds=start_seconds,
        end_seconds=current_start,
        text=text,
        language_code="en",
        speaker_label=None,
        confidence=None,
        words=words,
    )


def _create_candidate(
    *,
    candidate_id: str = "candidate_1",
    evidence_type: str = "discourse_pattern",
    transcript_text: str = "You know",
    segment_id: str = "segment_1",
    possible_transcription_error: bool = False,
) -> LinguisticCandidate:
    """Create one Gemini linguistic candidate."""

    return LinguisticCandidate(
        candidate_id=candidate_id,
        evidence_type=evidence_type,
        observation=(
            "The speaker uses a discourse marker."
        ),
        transcript_text=transcript_text,
        segment_id=segment_id,
        suggested_varieties=[],
        explanation=(
            "The expression should be verified "
            "against the transcript."
        ),
        is_quoted_or_scripted=False,
        possible_transcription_error=(
            possible_transcription_error
        ),
        is_generic_expression=False,
    )


def _create_request(
    *,
    candidates: list[LinguisticCandidate]
    | None = None,
    segments: list[TranscriptSegment]
    | None = None,
) -> SpacyVerificationRequest:
    """Create a valid spaCy verification request."""

    return SpacyVerificationRequest(
        candidates=(
            candidates
            if candidates is not None
            else [
                _create_candidate(),
            ]
        ),
        segments=(
            segments
            if segments is not None
            else [
                _create_segment(),
            ]
        ),
    )


def test_spacy_verification_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transcript-backed candidate should be verified."""

    _configure_settings(monkeypatch)
    _configure_spacy_model(monkeypatch)

    result = (
        spacy_evidence_verification_tool
        .verify_linguistic_evidence(
            _create_request()
        )
    )

    assert result.status == "success"
    assert result.model_name == (
        SPACY_MODEL_NAME
    )
    assert result.error is None

    assert len(result.candidates) == 1

    verified_candidate = (
        result.candidates[0]
    )

    assert verified_candidate.verified is True
    assert (
        verified_candidate
        .structure_confirmed
        is True
    )

    assert len(
        verified_candidate.occurrences
    ) == 1

    occurrence = (
        verified_candidate.occurrences[0]
    )

    assert occurrence.segment_id == (
        "segment_1"
    )
    assert occurrence.normalized_text == (
        "you know"
    )
    assert occurrence.start_seconds == pytest.approx(
    10.0,
    abs=1e-6,
    )
    assert occurrence.end_seconds == pytest.approx(
    10.6,
    abs=1e-6,
    )

    assert occurrence.lemmas
    assert occurrence.pos_tags
    assert occurrence.dependency_labels

    assert (
        verified_candidate
        .independent_occurrence_count
        == 1
    )

    assert (
        verified_candidate
        .duplicate_or_replayed_occurrences
        == 0
    )


def test_candidate_quote_is_case_insensitive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verification should normalize letter case."""

    _configure_settings(monkeypatch)
    _configure_spacy_model(monkeypatch)

    candidate = _create_candidate(
        transcript_text="you KNOW"
    )

    result = (
        spacy_evidence_verification_tool
        .verify_linguistic_evidence(
            _create_request(
                candidates=[
                    candidate,
                ]
            )
        )
    )

    assert result.status == "success"
    assert result.candidates[0].verified is True

    occurrence = (
        result.candidates[0]
        .occurrences[0]
    )

    assert occurrence.normalized_text == (
        "you know"
    )


def test_candidate_quote_normalizes_punctuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Punctuation should not block token matching."""

    _configure_settings(monkeypatch)
    _configure_spacy_model(monkeypatch)

    candidate = _create_candidate(
        transcript_text="You know,"
    )

    result = (
        spacy_evidence_verification_tool
        .verify_linguistic_evidence(
            _create_request(
                candidates=[
                    candidate,
                ]
            )
        )
    )

    assert result.status == "success"
    assert result.candidates[0].verified is True

    occurrence = (
        result.candidates[0]
        .occurrences[0]
    )

    assert occurrence.start_seconds == pytest.approx(
    10.0,
    abs=1e-6,
)

    assert occurrence.end_seconds == pytest.approx(
    10.6,
    abs=1e-6,
)


def test_unknown_segment_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A candidate referencing an unknown segment should fail."""

    _configure_settings(monkeypatch)
    _configure_spacy_model(monkeypatch)

    candidate = _create_candidate(
        segment_id="segment_999"
    )

    result = (
        spacy_evidence_verification_tool
        .verify_linguistic_evidence(
            _create_request(
                candidates=[
                    candidate,
                ]
            )
        )
    )

    assert result.status == "success"

    verified_candidate = (
        result.candidates[0]
    )

    assert verified_candidate.verified is False
    assert (
        verified_candidate
        .structure_confirmed
        is False
    )
    assert verified_candidate.occurrences == []

    assert verified_candidate.rejection_reason
    assert (
        "unknown"
        in verified_candidate
        .rejection_reason
        .lower()
    )


def test_missing_quote_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A quotation absent from its segment should fail."""

    _configure_settings(monkeypatch)
    _configure_spacy_model(monkeypatch)

    candidate = _create_candidate(
        transcript_text=(
            "This text does not exist"
        )
    )

    result = (
        spacy_evidence_verification_tool
        .verify_linguistic_evidence(
            _create_request(
                candidates=[
                    candidate,
                ]
            )
        )
    )

    assert result.status == "success"

    verified_candidate = (
        result.candidates[0]
    )

    assert verified_candidate.verified is False
    assert verified_candidate.occurrences == []

    assert (
        "could not be confirmed"
        in verified_candidate
        .rejection_reason
        .lower()
    )


def test_segment_without_words_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Segments without timestamped words should be skipped."""

    _configure_settings(monkeypatch)
    _configure_spacy_model(monkeypatch)

    empty_word_segment = (
        TranscriptSegment.model_construct(
            segment_id="segment_1",
            start_seconds=10.0,
            end_seconds=14.0,
            text=(
                "You know, our menu has "
                "new entries."
            ),
            language_code="en",
            speaker_label=None,
            confidence=None,
            words=[],
        )
    )

    result = (
        spacy_evidence_verification_tool
        .verify_linguistic_evidence(
            _create_request(
                segments=[
                    empty_word_segment,
                ]
            )
        )
    )

    assert result.status == "success"

    verified_candidate = (
        result.candidates[0]
    )

    assert verified_candidate.verified is False

    assert any(
        "no timestamped words"
        in warning.lower()
        for warning
        in verified_candidate
        .verification_warnings
    )


def test_grammar_structure_is_confirmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POS and dependency data should verify grammar evidence."""

    _configure_settings(monkeypatch)
    _configure_spacy_model(monkeypatch)

    segment = _create_segment(
        text=(
            "I have worked there since college."
        ),
        word_texts=[
            "I",
            "have",
            "worked",
            "there",
            "since",
            "college.",
        ],
    )

    candidate = _create_candidate(
        evidence_type="grammar",
        transcript_text=(
            "have worked there since college"
        ),
    )

    result = (
        spacy_evidence_verification_tool
        .verify_linguistic_evidence(
            _create_request(
                candidates=[
                    candidate,
                ],
                segments=[
                    segment,
                ],
            )
        )
    )

    assert result.status == "success"

    verified_candidate = (
        result.candidates[0]
    )

    assert verified_candidate.verified is True
    assert (
        verified_candidate
        .structure_confirmed
        is True
    )

    occurrence = (
        verified_candidate.occurrences[0]
    )

    assert occurrence.pos_tags
    assert occurrence.dependency_labels


def test_same_phrase_in_different_sentences_is_independent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Distinct sentence contexts should count independently."""

    _configure_settings(monkeypatch)
    _configure_spacy_model(monkeypatch)

    first_segment = _create_segment(
        segment_id="segment_1",
        text=(
            "You know, our menu has new entries."
        ),
        start_seconds=10.0,
    )

    second_segment = _create_segment(
        segment_id="segment_2",
        text=(
            "You know, the restaurant is nearby."
        ),
        start_seconds=20.0,
        word_texts=[
            "You",
            "know,",
            "the",
            "restaurant",
            "is",
            "nearby.",
        ],
    )

    candidate = _create_candidate()

    result = (
        spacy_evidence_verification_tool
        .verify_linguistic_evidence(
            _create_request(
                candidates=[
                    candidate,
                ],
                segments=[
                    first_segment,
                    second_segment,
                ],
            )
        )
    )

    verified_candidate = (
        result.candidates[0]
    )

    assert verified_candidate.verified is True
    assert len(
        verified_candidate.occurrences
    ) == 2

    assert (
        verified_candidate
        .independent_occurrence_count
        == 2
    )

    assert (
        verified_candidate
        .duplicate_or_replayed_occurrences
        == 0
    )


def test_repeated_identical_sentence_is_replayed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated identical sentences should not count independently."""

    _configure_settings(monkeypatch)
    _configure_spacy_model(monkeypatch)

    first_segment = _create_segment(
        segment_id="segment_1",
        text=(
            "You know, our menu has new entries."
        ),
        start_seconds=10.0,
    )

    second_segment = _create_segment(
        segment_id="segment_2",
        text=(
            "You know, our menu has new entries."
        ),
        start_seconds=20.0,
    )

    candidate = _create_candidate()

    result = (
        spacy_evidence_verification_tool
        .verify_linguistic_evidence(
            _create_request(
                candidates=[
                    candidate,
                ],
                segments=[
                    first_segment,
                    second_segment,
                ],
            )
        )
    )

    verified_candidate = (
        result.candidates[0]
    )

    assert verified_candidate.verified is True
    assert len(
        verified_candidate.occurrences
    ) == 2

    assert (
        verified_candidate
        .independent_occurrence_count
        == 1
    )

    assert (
        verified_candidate
        .duplicate_or_replayed_occurrences
        == 1
    )

    assert any(
        "repeated or replayed"
        in warning.lower()
        for warning
        in verified_candidate
        .verification_warnings
    )


def test_multiple_candidates_are_verified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tool should verify each candidate independently."""

    _configure_settings(monkeypatch)
    _configure_spacy_model(monkeypatch)

    candidates = [
        _create_candidate(
            candidate_id="candidate_1",
            transcript_text="You know",
        ),
        _create_candidate(
            candidate_id="candidate_2",
            evidence_type="vocabulary",
            transcript_text="new entries",
        ),
    ]

    result = (
        spacy_evidence_verification_tool
        .verify_linguistic_evidence(
            _create_request(
                candidates=candidates
            )
        )
    )

    assert result.status == "success"
    assert len(result.candidates) == 2

    assert all(
        candidate.verified
        for candidate in result.candidates
    )


def test_duplicate_segment_ids_are_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Duplicate segment IDs should produce controlled failure."""

    _configure_settings(monkeypatch)
    _configure_spacy_model(monkeypatch)

    first_segment = _create_segment(
        segment_id="segment_1",
    )

    second_segment = _create_segment(
        segment_id="segment_1",
        start_seconds=20.0,
    )

    result = (
        spacy_evidence_verification_tool
        .verify_linguistic_evidence(
            _create_request(
                segments=[
                    first_segment,
                    second_segment,
                ]
            )
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "INVALID_SEGMENT_REFERENCE"
    )

    assert result.error.retryable is False


def test_missing_spacy_model_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing spaCy model should produce terminal failure."""

    _configure_settings(monkeypatch)

    def raise_missing_model():
        raise RuntimeError(
            "spaCy model 'en_core_web_sm' was not found."
        )

    monkeypatch.setattr(
        spacy_evidence_verification_tool,
        "_load_spacy_model",
        raise_missing_model,
    )

    result = (
        spacy_evidence_verification_tool
        .verify_linguistic_evidence(
            _create_request()
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "SPACY_MODEL_NOT_FOUND"
    )

    assert result.error.retryable is False


def test_spacy_model_load_failure_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unexpected spaCy load failure should be terminal."""

    _configure_settings(monkeypatch)

    def raise_load_failure():
        raise RuntimeError(
            "spaCy model could not be loaded."
        )

    monkeypatch.setattr(
        spacy_evidence_verification_tool,
        "_load_spacy_model",
        raise_load_failure,
    )

    result = (
        spacy_evidence_verification_tool
        .verify_linguistic_evidence(
            _create_request()
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "SPACY_MODEL_LOAD_FAILED"
    )

    assert result.error.retryable is False


def test_spacy_processing_failure_is_controlled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unexpected spaCy processing failures should be controlled."""

    _configure_settings(monkeypatch)

    class BrokenNlp:
        """Mock broken spaCy pipeline."""

        def pipe(
            self,
            texts,
            batch_size=16,
        ):
            raise RuntimeError(
                "Mock spaCy processing failure"
            )

    monkeypatch.setattr(
        spacy_evidence_verification_tool,
        "_load_spacy_model",
        lambda: BrokenNlp(),
    )

    result = (
        spacy_evidence_verification_tool
        .verify_linguistic_evidence(
            _create_request()
        )
    )

    assert result.status == "terminal_failure"
    assert result.error is not None

    assert (
        result.error.error_code
        == "SPACY_PROCESSING_FAILED"
    )

    assert result.error.retryable is False
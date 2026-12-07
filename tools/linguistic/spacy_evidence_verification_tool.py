import logging
import re
from functools import lru_cache
from typing import Any

import spacy
from pydantic import ValidationError
from spacy.language import Language
from spacy.tokens import Doc, Span

from config.settings import get_settings
from models.error_models import (
    LinguisticAnalysisErrorCode,
    create_linguistic_analysis_error,
)
from models.linguistic_models import (
    LinguisticCandidate,
    SpacyVerificationRequest,
    SpacyVerificationResult,
    VerifiedLinguisticCandidate,
    VerifiedOccurrence,
)
from models.transcription_models import (
    TranscriptSegment,
    TranscriptWord,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME = (
    "spacy_evidence_verification_tool"
)

TIMESTAMP_TOLERANCE_SECONDS = 0.05


def _failure_result(
    *,
    model_name: str,
    error_code: LinguisticAnalysisErrorCode,
    message: str,
    user_message: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> SpacyVerificationResult:
    """Create a controlled failed spaCy result."""

    error = create_linguistic_analysis_error(
        component=COMPONENT_NAME,
        error_code=error_code,
        message=message,
        user_message=user_message,
        retryable=retryable,
        details=details,
    )

    return SpacyVerificationResult(
        status=(
            "retryable_failure"
            if retryable
            else "terminal_failure"
        ),
        model_name=model_name,
        candidates=[],
        warnings=[],
        error=error,
    )


@lru_cache(maxsize=1)
def _load_spacy_model() -> Language:
    """Load and cache the configured spaCy model."""

    settings = get_settings()
    model_name = settings.spacy_model_name

    try:
        nlp = spacy.load(model_name)

    except OSError as exc:
        raise RuntimeError(
            f"spaCy model '{model_name}' was not found. "
            "Install it with: "
            f"python -m spacy download {model_name}"
        ) from exc

    except Exception as exc:
        raise RuntimeError(
            f"spaCy model '{model_name}' could not be "
            f"loaded: {exc}"
        ) from exc

    required_components = {
        "parser",
        "lemmatizer",
    }

    missing_components = (
        required_components
        - set(nlp.pipe_names)
    )

    if missing_components:
        raise RuntimeError(
            "The configured spaCy model is missing "
            "required components: "
            f"{sorted(missing_components)}"
        )

    return nlp


def _normalize_token_text(
    text: str,
) -> str:
    """Normalize one token for controlled matching."""

    normalized_text = (
        text.strip()
        .lower()
        .replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
    )

    normalized_text = re.sub(
        r"^[^\w']+|[^\w']+$",
        "",
        normalized_text,
        flags=re.UNICODE,
    )

    return normalized_text


def _normalized_phrase_tokens(
    text: str,
    nlp: Language,
) -> list[str]:
    """Tokenize and normalize a candidate quotation."""

    document = nlp.make_doc(text)

    normalized_tokens: list[str] = []

    for token in document:
        normalized_text = _normalize_token_text(
            token.text
        )

        if normalized_text:
            normalized_tokens.append(
                normalized_text
            )

    return normalized_tokens


def _normalized_word_tokens(
    words: list[TranscriptWord],
) -> list[str]:
    """Normalize Agent 2 timestamped words."""

    normalized_tokens: list[str] = []

    for word in words:
        normalized_text = _normalize_token_text(
            word.text
        )

        if normalized_text:
            normalized_tokens.append(
                normalized_text
            )

    return normalized_tokens


def _find_subsequence_indexes(
    *,
    source_tokens: list[str],
    target_tokens: list[str],
) -> list[tuple[int, int]]:
    """
    Find contiguous target-token occurrences.

    The returned end index is exclusive.
    """

    if (
        not source_tokens
        or not target_tokens
        or len(target_tokens)
        > len(source_tokens)
    ):
        return []

    matches: list[
        tuple[int, int]
    ] = []

    maximum_start = (
        len(source_tokens)
        - len(target_tokens)
    )

    for start_index in range(
        maximum_start + 1
    ):
        end_index = (
            start_index
            + len(target_tokens)
        )

        if (
            source_tokens[
                start_index:end_index
            ]
            == target_tokens
        ):
            matches.append(
                (
                    start_index,
                    end_index,
                )
            )

    return matches


def _find_character_spans(
    *,
    document: Doc,
    candidate_text: str,
) -> list[Span]:
    """Find exact case-insensitive spans in a spaCy document."""

    document_text_lower = (
        document.text.lower()
    )

    candidate_text_lower = (
        candidate_text.strip().lower()
    )

    if not candidate_text_lower:
        return []

    spans: list[Span] = []
    search_start = 0

    while True:
        character_start = (
            document_text_lower.find(
                candidate_text_lower,
                search_start,
            )
        )

        if character_start < 0:
            break

        character_end = (
            character_start
            + len(candidate_text_lower)
        )

        span = document.char_span(
            character_start,
            character_end,
            alignment_mode="expand",
        )

        if span is not None:
            spans.append(span)

        search_start = character_end

    return spans


def _find_spacy_token_span(
    *,
    document: Doc,
    candidate_text: str,
) -> Span | None:
    """Find one candidate token span in a spaCy document."""

    character_spans = _find_character_spans(
        document=document,
        candidate_text=candidate_text,
    )

    if character_spans:
        return character_spans[0]

    candidate_document = (
        document.vocab.make_doc(
            candidate_text
        )
    )

    normalized_candidate_tokens: list[str] = []

    for token in candidate_document:
        normalized_text = _normalize_token_text(
            token.text
        )

        if normalized_text:
            normalized_candidate_tokens.append(
                normalized_text
            )

    normalized_document_tokens = [
        _normalize_token_text(token.text)
        for token in document
        if _normalize_token_text(
            token.text
        )
    ]

    token_matches = _find_subsequence_indexes(
        source_tokens=(
            normalized_document_tokens
        ),
        target_tokens=(
            normalized_candidate_tokens
        ),
    )

    if not token_matches:
        return None

    token_start, token_end = token_matches[0]

    return document[
        token_start:token_end
    ]


def _sentence_for_span(
    span: Span,
) -> str:
    """Return the sentence containing a verified span."""

    try:
        sentence_text = span.sent.text.strip()

    except ValueError:
        sentence_text = span.text.strip()

    return (
        sentence_text
        or span.text.strip()
    )


def _find_sentence_for_word_interval(
    *,
    document: Doc,
    segment: TranscriptSegment,
    word_start_index: int,
    word_end_index: int,
) -> str:
    """Find sentence text for a timestamped word interval."""

    if not segment.words:
        return segment.text.strip()

    target_words = segment.words[
        word_start_index:word_end_index
    ]

    if not target_words:
        return segment.text.strip()

    target_text = " ".join(
        word.text
        for word in target_words
    ).strip()

    normalized_target = " ".join(
        target_text.lower().split()
    )

    for sentence in document.sents:
        normalized_sentence = " ".join(
            sentence.text.lower().split()
        )

        if (
            normalized_target
            in normalized_sentence
        ):
            return sentence.text.strip()

    return target_text


def _parse_is_available(
    *,
    candidate: LinguisticCandidate,
    span: Span,
) -> bool:
    """
    Confirm transcript structure and parse availability.

    For vocabulary, regional phrases, and discourse markers,
    a non-empty matched token span is sufficient.

    For grammar candidates, this confirms only that spaCy
    produced POS and dependency annotations. It does not prove
    the proposed grammar interpretation or regional association.
    """

    meaningful_tokens = [
        token
        for token in span
        if not token.is_space
        and not token.is_punct
    ]

    if not meaningful_tokens:
        return False

    if candidate.evidence_type in {
        "vocabulary",
        "regional_phrase",
        "discourse_pattern",
    }:
        return True

    if candidate.evidence_type == "grammar":
        has_pos_analysis = all(
            bool(token.pos_)
            for token in meaningful_tokens
        )

        has_dependency_analysis = all(
            bool(token.dep_)
            for token in meaningful_tokens
        )

        return (
            has_pos_analysis
            and has_dependency_analysis
        )

    return False


def _build_verified_occurrence(
    *,
    candidate: LinguisticCandidate,
    segment: TranscriptSegment,
    document: Doc,
    word_start_index: int,
    word_end_index: int,
) -> VerifiedOccurrence:
    """Build one timestamped verified occurrence."""

    matched_words = segment.words[
        word_start_index:word_end_index
    ]

    if not matched_words:
        raise ValueError(
            "The matched word interval is empty."
        )

    start_seconds = (
        matched_words[0].start_seconds
    )

    end_seconds = (
        matched_words[-1].end_seconds
    )

    if end_seconds <= start_seconds:
        raise ValueError(
            "The matched occurrence has invalid "
            "timestamps."
        )

    spacy_span = _find_spacy_token_span(
        document=document,
        candidate_text=(
            candidate.transcript_text
        ),
    )

    if spacy_span is None:
        matched_text = " ".join(
            word.text
            for word in matched_words
        ).strip()

        # parsed_fallback = document[
        #     0:0
        # ]

        token_start_index = 0
        token_end_index = len(
            matched_words
        )

        lemmas = [
            _normalize_token_text(
                word.text
            )
            for word in matched_words
            if _normalize_token_text(
                word.text
            )
        ]

        pos_tags: list[str] = []
        dependency_labels: list[str] = []

        sentence_text = (
            _find_sentence_for_word_interval(
                document=document,
                segment=segment,
                word_start_index=(
                    word_start_index
                ),
                word_end_index=(
                    word_end_index
                ),
            )
        )

        # del parsed_fallback

    else:
        matched_text = (
            spacy_span.text.strip()
        )

        token_start_index = (
            spacy_span.start
        )

        token_end_index = (
            spacy_span.end
        )

        lemmas = [
            (
                token.lemma_.lower()
                if token.lemma_
                else token.text.lower()
            )
            for token in spacy_span
            if not token.is_space
            and not token.is_punct
        ]

        pos_tags = [
            token.pos_
            for token in spacy_span
            if not token.is_space
            and not token.is_punct
            and token.pos_
        ]

        dependency_labels = [
            token.dep_
            for token in spacy_span
            if not token.is_space
            and not token.is_punct
            and token.dep_
        ]

        sentence_text = _sentence_for_span(
            spacy_span
        )

    normalized_text = " ".join(
        normalized_word
        for word in matched_words
        if (
            normalized_word
            := _normalize_token_text(
                word.text
            )
        )
    )

    return VerifiedOccurrence(
        segment_id=segment.segment_id,
        matched_text=matched_text,
        normalized_text=normalized_text,
        sentence_text=sentence_text,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        token_start_index=token_start_index,
        token_end_index=token_end_index,
        lemmas=lemmas,
        pos_tags=pos_tags,
        dependency_labels=(
            dependency_labels
        ),
    )


def _occurrence_identity(
    occurrence: VerifiedOccurrence,
) -> tuple[str, str]:
    """Return a normalized occurrence identity."""

    normalized_sentence = " ".join(
        occurrence.sentence_text
        .lower()
        .split()
    )

    return (
        occurrence.normalized_text,
        normalized_sentence,
    )


def _mark_independent_occurrences(
    occurrences: list[VerifiedOccurrence],
) -> tuple[int, int]:
    """Count independent and replayed occurrences."""

    seen_identities: set[
        tuple[str, str]
    ] = set()

    independent_count = 0
    replayed_count = 0

    for occurrence in occurrences:
        identity = _occurrence_identity(
            occurrence
        )

        if identity in seen_identities:
            replayed_count += 1
            continue

        seen_identities.add(identity)
        independent_count += 1

    return (
        independent_count,
        replayed_count,
    )


def _find_occurrences_in_segment(
    *,
    candidate: LinguisticCandidate,
    candidate_tokens: list[str],
    segment: TranscriptSegment,
    document: Doc,
) -> tuple[
    list[VerifiedOccurrence],
    list[str],
]:
    """Find candidate occurrences in one segment."""

    occurrences: list[
        VerifiedOccurrence
    ] = []

    warnings: list[str] = []

    if not segment.words:
        warnings.append(
            f"Segment '{segment.segment_id}' contains "
            "no timestamped words and was skipped."
        )

        return occurrences, warnings

    normalized_segment_words = (
        _normalized_word_tokens(
            segment.words
        )
    )

    word_matches = _find_subsequence_indexes(
        source_tokens=(
            normalized_segment_words
        ),
        target_tokens=candidate_tokens,
    )

    for (
        word_start_index,
        word_end_index,
    ) in word_matches:
        try:
            occurrence = (
                _build_verified_occurrence(
                    candidate=candidate,
                    segment=segment,
                    document=document,
                    word_start_index=(
                        word_start_index
                    ),
                    word_end_index=(
                        word_end_index
                    ),
                )
            )

        except (
            TypeError,
            ValueError,
        ) as exc:
            warnings.append(
                "A candidate occurrence could not be "
                f"mapped to timestamps: {exc}"
            )
            continue

        occurrences.append(
            occurrence
        )

    return occurrences, warnings


def _verify_candidate(
    *,
    candidate: LinguisticCandidate,
    segments: list[TranscriptSegment],
    documents_by_segment_id: dict[str, Doc],
    nlp: Language,
) -> VerifiedLinguisticCandidate:
    """Verify one Gemini candidate against Agent 2 data."""

    segment_by_id = {
        segment.segment_id: segment
        for segment in segments
    }

    referenced_segment = segment_by_id.get(
        candidate.segment_id
    )

    if referenced_segment is None:
        return VerifiedLinguisticCandidate(
            candidate=candidate,
            verified=False,
            structure_confirmed=False,
            occurrences=[],
            independent_occurrence_count=0,
            duplicate_or_replayed_occurrences=0,
            verification_warnings=[],
            rejection_reason=(
                "The candidate references an unknown "
                "transcript segment. "
                f"Candidate text: "
                f"{candidate.transcript_text!r}. "
                f"Segment ID: "
                f"{candidate.segment_id!r}."
            ),
        )

    candidate_tokens = _normalized_phrase_tokens(
        candidate.transcript_text,
        nlp,
    )

    if not candidate_tokens:
        return VerifiedLinguisticCandidate(
            candidate=candidate,
            verified=False,
            structure_confirmed=False,
            occurrences=[],
            independent_occurrence_count=0,
            duplicate_or_replayed_occurrences=0,
            verification_warnings=[],
            rejection_reason=(
                "The candidate quotation contains no "
                "meaningful tokens."
            ),
        )

    referenced_document = (
        documents_by_segment_id[
            candidate.segment_id
        ]
    )

    (
        referenced_occurrences,
        verification_warnings,
    ) = _find_occurrences_in_segment(
        candidate=candidate,
        candidate_tokens=candidate_tokens,
        segment=referenced_segment,
        document=referenced_document,
    )

    if not referenced_occurrences:
        return VerifiedLinguisticCandidate(
            candidate=candidate,
            verified=False,
            structure_confirmed=False,
            occurrences=[],
            independent_occurrence_count=0,
            duplicate_or_replayed_occurrences=0,
            verification_warnings=list(
                dict.fromkeys(
                    verification_warnings
                )
            ),
            rejection_reason=(
                "The candidate quotation could not be "
                "mapped to a contiguous sequence of "
                "Agent 2 timestamped words in its "
                "referenced segment. "
                f"Candidate text: "
                f"{candidate.transcript_text!r}. "
                f"Segment ID: "
                f"{candidate.segment_id!r}. "
                f"Segment text: "
                f"{referenced_segment.text!r}."
            ),
        )

    all_occurrences = list(
        referenced_occurrences
    )

    for segment in segments:
        if (
            segment.segment_id
            == candidate.segment_id
        ):
            continue

        document = (
            documents_by_segment_id[
                segment.segment_id
            ]
        )

        (
            additional_occurrences,
            additional_warnings,
        ) = _find_occurrences_in_segment(
            candidate=candidate,
            candidate_tokens=candidate_tokens,
            segment=segment,
            document=document,
        )

        all_occurrences.extend(
            additional_occurrences
        )

        verification_warnings.extend(
            additional_warnings
        )

    referenced_span = _find_spacy_token_span(
        document=referenced_document,
        candidate_text=(
            candidate.transcript_text
        ),
    )

    structure_confirmed = bool(
        referenced_span is not None
        and _parse_is_available(
            candidate=candidate,
            span=referenced_span,
        )
    )

    if (
        candidate.evidence_type == "grammar"
        and not structure_confirmed
    ):
        return VerifiedLinguisticCandidate(
            candidate=candidate,
            verified=False,
            structure_confirmed=False,
            occurrences=all_occurrences,
            independent_occurrence_count=0,
            duplicate_or_replayed_occurrences=0,
            verification_warnings=list(
                dict.fromkeys(
                    verification_warnings
                )
            ),
            rejection_reason=(
                "The grammar quotation exists in the "
                "timestamped transcript, but spaCy did "
                "not provide a usable POS and dependency "
                "parse for the matched clause. This does "
                "not assess regional association."
            ),
        )

    (
        independent_count,
        replayed_count,
    ) = _mark_independent_occurrences(
        all_occurrences
    )

    if replayed_count > 0:
        verification_warnings.append(
            f"{replayed_count} repeated or replayed "
            "occurrence(s) were excluded from the "
            "independent occurrence count."
        )

    return VerifiedLinguisticCandidate(
        candidate=candidate,
        verified=True,
        structure_confirmed=(
            structure_confirmed
        ),
        occurrences=all_occurrences,
        independent_occurrence_count=(
            independent_count
        ),
        duplicate_or_replayed_occurrences=(
            replayed_count
        ),
        verification_warnings=list(
            dict.fromkeys(
                verification_warnings
            )
        ),
        rejection_reason=None,
    )


def verify_linguistic_evidence(
    request: SpacyVerificationRequest,
) -> SpacyVerificationResult:
    """
    Verify Gemini candidates using spaCy and timestamps.

    The tool:
    - confirms candidate quotations,
    - validates segment references,
    - maps quotations to Agent 2 word timestamps,
    - records lemma, POS, and dependency metadata,
    - counts independent and replayed occurrences.

    It does not verify regional associations or prove that
    Gemini's grammatical interpretation is correct.
    """

    logger.info(
        "spaCy Evidence Verification Tool started"
    )

    settings = get_settings()
    model_name = settings.spacy_model_name

    try:
        validated_request = (
            SpacyVerificationRequest
            .model_validate(request)
        )

    except ValidationError as exc:
        return _failure_result(
            model_name=model_name,
            error_code=(
                LinguisticAnalysisErrorCode
                .INVALID_REQUEST
            ),
            message=(
                "The spaCy verification request failed "
                f"Pydantic validation: {exc}"
            ),
            user_message=(
                "The linguistic-evidence verification "
                "request is invalid."
            ),
            retryable=False,
        )

    try:
        nlp = _load_spacy_model()

    except RuntimeError as exc:
        normalized_message = (
            str(exc).lower()
        )

        error_code = (
            LinguisticAnalysisErrorCode
            .SPACY_MODEL_NOT_FOUND
            if "was not found"
            in normalized_message
            else LinguisticAnalysisErrorCode
            .SPACY_MODEL_LOAD_FAILED
        )

        return _failure_result(
            model_name=model_name,
            error_code=error_code,
            message=str(exc),
            user_message=(
                "The configured English linguistic "
                "model could not be loaded."
            ),
            retryable=False,
        )

    try:
        segment_ids = [
            segment.segment_id
            for segment
            in validated_request.segments
        ]

        if len(segment_ids) != len(
            set(segment_ids)
        ):
            return _failure_result(
                model_name=model_name,
                error_code=(
                    LinguisticAnalysisErrorCode
                    .INVALID_SEGMENT_REFERENCE
                ),
                message=(
                    "The spaCy verification request "
                    "contains duplicate segment IDs."
                ),
                user_message=(
                    "The transcript segments are invalid."
                ),
                retryable=False,
            )

        segment_texts = [
            segment.text
            for segment
            in validated_request.segments
        ]

        parsed_documents = list(
            nlp.pipe(
                segment_texts,
                batch_size=16,
            )
        )

        documents_by_segment_id = {
            segment.segment_id: document
            for segment, document in zip(
                validated_request.segments,
                parsed_documents,
                strict=True,
            )
        }

        verified_candidates = [
            _verify_candidate(
                candidate=candidate,
                segments=(
                    validated_request.segments
                ),
                documents_by_segment_id=(
                    documents_by_segment_id
                ),
                nlp=nlp,
            )
            for candidate
            in validated_request.candidates
        ]

    except Exception as exc:
        logger.exception(
            "spaCy evidence verification failed"
        )

        return _failure_result(
            model_name=model_name,
            error_code=(
                LinguisticAnalysisErrorCode
                .SPACY_PROCESSING_FAILED
            ),
            message=(
                "spaCy evidence verification failed: "
                f"{exc}"
            ),
            user_message=(
                "The linguistic evidence could not be "
                "verified."
            ),
            retryable=False,
            details={
                "exception_type": (
                    type(exc).__name__
                ),
            },
        )

    verified_count = sum(
        1
        for candidate in verified_candidates
        if candidate.verified
    )

    warnings = list(
        dict.fromkeys(
            warning
            for candidate
            in verified_candidates
            for warning
            in candidate.verification_warnings
        )
    )

    logger.info(
        "spaCy Evidence Verification Tool completed: "
        "%s of %s candidate(s) verified",
        verified_count,
        len(verified_candidates),
    )

    return SpacyVerificationResult(
        status="success",
        model_name=model_name,
        candidates=verified_candidates,
        warnings=warnings,
        error=None,
    )
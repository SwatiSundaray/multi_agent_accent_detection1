# import logging
# import re
# from collections import defaultdict
# from typing import Any, Final

# from pydantic import ValidationError

# from models.linguistic_models import (
#     LinguisticEvidence,
#     LinguisticEvidenceValidationRequest,
#     LinguisticEvidenceValidationResult,
# )
# from models.transcription_models import (
#     TranscriptSegment,
# )


# logger = logging.getLogger(__name__)


# COMPONENT_NAME: Final[str] = (
#     "linguistic_evidence_validation_tool"
# )

# TIMESTAMP_TOLERANCE_SECONDS: Final[float] = 0.05


# def _normalize_text(
#     text: str,
# ) -> str:
#     """Normalize transcript text for controlled comparison."""

#     normalized_text = (
#         text.strip()
#         .lower()
#         .replace("’", "'")
#         .replace("‘", "'")
#         .replace("“", '"')
#         .replace("”", '"')
#     )

#     normalized_text = re.sub(
#         r"\s+",
#         " ",
#         normalized_text,
#     )

#     normalized_text = re.sub(
#         r"[^\w\s']",
#         "",
#         normalized_text,
#         flags=re.UNICODE,
#     )

#     return normalized_text.strip()


# def _normalize_url_domain(
#     source_url: str,
# ) -> str:
#     """Normalize a source URL for duplicate comparison."""

#     normalized_url = (
#         source_url.strip()
#         .lower()
#         .rstrip("/")
#     )

#     return normalized_url


# def _add_rejection_reason(
#     *,
#     rejection_reasons: dict[str, list[str]],
#     evidence_id: str,
#     reason: str,
# ) -> None:
#     """Append one unique rejection reason."""

#     existing_reasons = rejection_reasons.setdefault(
#         evidence_id,
#         [],
#     )

#     if reason not in existing_reasons:
#         existing_reasons.append(reason)


# def _find_segment(
#     *,
#     evidence: LinguisticEvidence,
#     segments_by_id: dict[
#         str,
#         TranscriptSegment,
#     ],
# ) -> TranscriptSegment | None:
#     """Return the segment referenced by evidence."""

#     return segments_by_id.get(
#         evidence.segment_id
#     )


# def _quoted_text_exists(
#     *,
#     evidence: LinguisticEvidence,
#     segment: TranscriptSegment,
# ) -> bool:
#     """Confirm that quoted evidence exists in the segment."""

#     normalized_quote = _normalize_text(
#         evidence.transcript_text
#     )

#     normalized_segment = _normalize_text(
#         segment.text
#     )

#     if not normalized_quote:
#         return False

#     return (
#         normalized_quote
#         in normalized_segment
#     )


# def _timestamps_inside_segment(
#     *,
#     evidence: LinguisticEvidence,
#     segment: TranscriptSegment,
# ) -> bool:
#     """Confirm evidence timestamps remain within its segment."""

#     return bool(
#         evidence.start_seconds
#         >= (
#             segment.start_seconds
#             - TIMESTAMP_TOLERANCE_SECONDS
#         )
#         and evidence.end_seconds
#         <= (
#             segment.end_seconds
#             + TIMESTAMP_TOLERANCE_SECONDS
#         )
#         and evidence.end_seconds
#         > evidence.start_seconds
#     )


# def _matching_word_interval_exists(
#     *,
#     evidence: LinguisticEvidence,
#     segment: TranscriptSegment,
# ) -> bool:
#     """
#     Confirm timestamps and text map to Agent 2 words.

#     Evidence without word-level timestamp records is rejected
#     because Agent 2 currently supplies native word timestamps.
#     """

#     if not segment.words:
#         return False

#     overlapping_words = [
#         word
#         for word in segment.words
#         if (
#             word.end_seconds
#             > (
#                 evidence.start_seconds
#                 - TIMESTAMP_TOLERANCE_SECONDS
#             )
#             and word.start_seconds
#             < (
#                 evidence.end_seconds
#                 + TIMESTAMP_TOLERANCE_SECONDS
#             )
#         )
#     ]

#     if not overlapping_words:
#         return False

#     mapped_text = " ".join(
#         word.text
#         for word in overlapping_words
#     )

#     normalized_evidence = _normalize_text(
#         evidence.transcript_text
#     )

#     normalized_mapped_text = _normalize_text(
#         mapped_text
#     )

#     if not normalized_evidence:
#         return False

#     text_matches = bool(
#         normalized_evidence
#         in normalized_mapped_text
#         or normalized_mapped_text
#         in normalized_evidence
#     )

#     if not text_matches:
#         return False

#     mapped_start = (
#         overlapping_words[0].start_seconds
#     )

#     mapped_end = (
#         overlapping_words[-1].end_seconds
#     )

#     timestamps_match = bool(
#         abs(
#             mapped_start
#             - evidence.start_seconds
#         )
#         <= TIMESTAMP_TOLERANCE_SECONDS
#         and abs(
#             mapped_end
#             - evidence.end_seconds
#         )
#         <= TIMESTAMP_TOLERANCE_SECONDS
#     )

#     return timestamps_match


# def _sources_are_valid(
#     evidence: LinguisticEvidence,
# ) -> bool:
#     """Confirm evidence has usable supporting sources."""

#     if not evidence.sources:
#         return False

#     seen_source_urls: set[str] = set()

#     for source in evidence.sources:
#         normalized_url = (
#             _normalize_url_domain(
#                 source.source_url
#             )
#         )

#         if not normalized_url:
#             return False

#         if normalized_url in seen_source_urls:
#             continue

#         seen_source_urls.add(
#             normalized_url
#         )

#         if not source.supported_claim.strip():
#             return False

#         if not source.supported_varieties:
#             return False

#         if source.authority_score <= 0:
#             return False

#     return bool(seen_source_urls)


# def _source_varieties_support_evidence(
#     evidence: LinguisticEvidence,
# ) -> bool:
#     """
#     Confirm evidence varieties are supported by its sources.

#     Each evidence-level variety must appear in at least one
#     source record.
#     """

#     source_varieties = {
#         variety.strip().lower()
#         for source in evidence.sources
#         for variety in (
#             source.supported_varieties
#         )
#         if variety.strip()
#     }

#     evidence_varieties = {
#         variety.strip().lower()
#         for variety in (
#             evidence.supported_varieties
#         )
#         if variety.strip()
#     }

#     if not evidence_varieties:
#         return False

#     return evidence_varieties.issubset(
#         source_varieties
#     )


# def _validate_reliability(
#     *,
#     evidence: LinguisticEvidence,
#     minimum_reliability: float,
#     maximum_runtime_reliability: float,
# ) -> list:
#     """Validate evidence reliability and runtime cap."""

#     reasons: list[str] = []

#     if (
#         evidence.reliability
#         < minimum_reliability
#     ):
#         reasons.append(
#             "Evidence reliability is below the "
#             f"{minimum_reliability:.2f} minimum."
#         )

#     if (
#         evidence.reliability
#         > maximum_runtime_reliability
#     ):
#         reasons.append(
#             "Evidence reliability exceeds the runtime "
#             f"maximum of "
#             f"{maximum_runtime_reliability:.2f}."
#         )

#     return reasons


# def _find_duplicate_evidence_ids(
#     evidence_items: list[LinguisticEvidence],
# ) -> set:
#     """Find duplicate evidence IDs."""

#     evidence_id_counts: dict[str, int] = (
#         defaultdict(int)
#     )

#     for evidence in evidence_items:
#         evidence_id_counts[
#             evidence.evidence_id
#         ] += 1

#     return {
#         evidence_id
#         for (
#             evidence_id,
#             count,
#         ) in evidence_id_counts.items()
#         if count > 1
#     }


# def _evidence_identity(
#     evidence: LinguisticEvidence,
# ) -> tuple[
#     str,
#     str,
#     str,
#     tuple[str, ...],
# ]:
#     """Return a normalized semantic evidence identity."""

#     supported_varieties = tuple(
#         sorted(
#             variety.strip().lower()
#             for variety in (
#                 evidence.supported_varieties
#             )
#             if variety.strip()
#         )
#     )

#     return (
#         evidence.evidence_type,
#         evidence.segment_id,
#         _normalize_text(
#             evidence.transcript_text
#         ),
#         supported_varieties,
#     )


# def _find_semantic_duplicates(
#     evidence_items: list[LinguisticEvidence],
# ) -> set:
#     """Find observations representing duplicate evidence."""

#     seen_identities: dict[
#         tuple[
#             str,
#             str,
#             str,
#             tuple[str, ...],
#         ],
#         str,
#     ] = {}

#     duplicate_ids: set[str] = set()

#     for evidence in evidence_items:
#         identity = _evidence_identity(
#             evidence
#         )

#         existing_id = seen_identities.get(
#             identity
#         )

#         if existing_id is not None:
#             duplicate_ids.add(
#                 evidence.evidence_id
#             )
#             continue

#         seen_identities[identity] = (
#             evidence.evidence_id
#         )

#     return duplicate_ids


# def _validate_single_evidence(
#     *,
#     evidence: LinguisticEvidence,
#     segments_by_id: dict[
#         str,
#         TranscriptSegment,
#     ],
#     minimum_reliability: float,
#     maximum_runtime_reliability: float,
# ) -> list:
#     """Return validation failures for one evidence item."""

#     reasons: list[str] = []

#     segment = _find_segment(
#         evidence=evidence,
#         segments_by_id=segments_by_id,
#     )

#     if segment is None:
#         reasons.append(
#             "The referenced transcript segment does "
#             "not exist."
#         )

#         return reasons

#     if not _quoted_text_exists(
#         evidence=evidence,
#         segment=segment,
#     ):
#         reasons.append(
#             "The quoted evidence text does not exist "
#             "in the referenced transcript segment."
#         )

#     if not _timestamps_inside_segment(
#         evidence=evidence,
#         segment=segment,
#     ):
#         reasons.append(
#             "Evidence timestamps fall outside the "
#             "referenced transcript segment."
#         )

#     if not _matching_word_interval_exists(
#         evidence=evidence,
#         segment=segment,
#     ):
#         reasons.append(
#             "Evidence text and timestamps could not be "
#             "mapped to Agent 2 word records."
#         )

#     if not evidence.supported_varieties:
#         reasons.append(
#             "Evidence does not contain a supported "
#             "English variety."
#         )

#     if not _sources_are_valid(
#         evidence
#     ):
#         reasons.append(
#             "Evidence does not contain valid "
#             "authoritative-source support."
#         )

#     elif not _source_varieties_support_evidence(
#         evidence
#     ):
#         reasons.append(
#             "The evidence-level regional varieties are "
#             "not supported by the attached sources."
#         )

#     reasons.extend(
#         _validate_reliability(
#             evidence=evidence,
#             minimum_reliability=(
#                 minimum_reliability
#             ),
#             maximum_runtime_reliability=(
#                 maximum_runtime_reliability
#             ),
#         )
#     )

#     if (
#         evidence.possible_transcription_error
#         and evidence.reliability >= 0.40
#     ):
#         reasons.append(
#             "Evidence marked as a possible transcription "
#             "error cannot retain high reliability."
#         )

#     if (
#         evidence.is_quoted_or_scripted
#         and evidence.content_context
#         == "spontaneous"
#     ):
#         reasons.append(
#             "Evidence is marked scripted or quoted but "
#             "the content context is spontaneous."
#         )

#     return list(
#         dict.fromkeys(reasons)
#     )


# def _build_invalid_request_result(
#     message: str,
# ) -> LinguisticEvidenceValidationResult:
#     """Return a controlled invalid-request result."""

#     return LinguisticEvidenceValidationResult(
#         valid_evidence=[],
#         rejected_evidence_ids=[],
#         rejection_reasons={
#             "__request__": [
#                 message,
#             ],
#         },
#         duplicate_evidence_ids=[],
#         warnings=[
#             (
#                 "The linguistic-evidence validation "
#                 "request was invalid."
#             )
#         ],
#     )


# def validate_linguistic_evidence(
#     request: LinguisticEvidenceValidationRequest,
# ) -> LinguisticEvidenceValidationResult:
#     """
#     Validate Agent 3 linguistic evidence deterministically.

#     This tool:
#     - confirms quoted text exists,
#     - confirms segment and word timestamps,
#     - validates source support,
#     - enforces reliability thresholds,
#     - removes duplicate evidence,
#     - rejects unsupported structured evidence.
#     """

#     logger.info(
#         "Linguistic Evidence Validation Tool started"
#     )

#     try:
#         validated_request = (
#             LinguisticEvidenceValidationRequest
#             .model_validate(request)
#         )

#     except ValidationError as exc:
#         logger.error(
#             "Linguistic-evidence request validation "
#             "failed: %s",
#             exc,
#         )

#         return _build_invalid_request_result(
#             "The linguistic-evidence request failed "
#             f"Pydantic validation: {exc}"
#         )

#     segment_ids = [
#         segment.segment_id
#         for segment in (
#             validated_request.segments
#         )
#     ]

#     if len(segment_ids) != len(
#         set(segment_ids)
#     ):
#         return _build_invalid_request_result(
#             "Transcript segment IDs must be unique."
#         )

#     segments_by_id = {
#         segment.segment_id: segment
#         for segment in (
#             validated_request.segments
#         )
#     }

#     duplicate_evidence_ids = (
#         _find_duplicate_evidence_ids(
#             validated_request.evidence
#         )
#     )

#     semantic_duplicate_ids = (
#         _find_semantic_duplicates(
#             validated_request.evidence
#         )
#     )

#     all_duplicate_ids = (
#         duplicate_evidence_ids
#         | semantic_duplicate_ids
#     )

#     valid_evidence: list[
#         LinguisticEvidence
#     ] = []

#     rejected_evidence_ids: list[str] = []

#     rejection_reasons: dict[
#         str,
#         list[str],
#     ] = {}

#     warnings: list[str] = []

#     seen_rejected_ids: set[str] = set()

#     for evidence in validated_request.evidence:
#         if (
#             evidence.evidence_id
#             in all_duplicate_ids
#         ):
#             _add_rejection_reason(
#                 rejection_reasons=(
#                     rejection_reasons
#                 ),
#                 evidence_id=(
#                     evidence.evidence_id
#                 ),
#                 reason=(
#                     "The evidence duplicates another "
#                     "linguistic observation."
#                 ),
#             )

#             if (
#                 evidence.evidence_id
#                 not in seen_rejected_ids
#             ):
#                 rejected_evidence_ids.append(
#                     evidence.evidence_id
#                 )

#                 seen_rejected_ids.add(
#                     evidence.evidence_id
#                 )

#             continue

#         evidence_failures = (
#             _validate_single_evidence(
#                 evidence=evidence,
#                 segments_by_id=segments_by_id,
#                 minimum_reliability=(
#                     validated_request
#                     .minimum_reliability
#                 ),
#                 maximum_runtime_reliability=(
#                     validated_request
#                     .maximum_runtime_reliability
#                 ),
#             )
#         )

#         if evidence_failures:
#             for reason in evidence_failures:
#                 _add_rejection_reason(
#                     rejection_reasons=(
#                         rejection_reasons
#                     ),
#                     evidence_id=(
#                         evidence.evidence_id
#                     ),
#                     reason=reason,
#                 )

#             if (
#                 evidence.evidence_id
#                 not in seen_rejected_ids
#             ):
#                 rejected_evidence_ids.append(
#                     evidence.evidence_id
#                 )

#                 seen_rejected_ids.add(
#                     evidence.evidence_id
#                 )

#             continue

#         valid_evidence.append(
#             evidence
#         )

#     if all_duplicate_ids:
#         warnings.append(
#             f"{len(all_duplicate_ids)} duplicate "
#             "linguistic evidence item(s) were rejected."
#         )

#     if rejected_evidence_ids:
#         warnings.append(
#             f"{len(rejected_evidence_ids)} linguistic "
#             "evidence item(s) failed final validation."
#         )

#     if (
#         validated_request.evidence
#         and not valid_evidence
#     ):
#         warnings.append(
#             "No linguistic evidence passed final "
#             "validation."
#         )

#     result = LinguisticEvidenceValidationResult(
#         valid_evidence=valid_evidence,
#         rejected_evidence_ids=(
#             rejected_evidence_ids
#         ),
#         rejection_reasons=(
#             rejection_reasons
#         ),
#         duplicate_evidence_ids=sorted(
#             all_duplicate_ids
#         ),
#         warnings=list(
#             dict.fromkeys(warnings)
#         ),
#     )

#     logger.info(
#         "Linguistic Evidence Validation Tool completed: "
#         "%s valid, %s rejected",
#         len(result.valid_evidence),
#         len(result.rejected_evidence_ids),
#     )

#     return result
import logging
import re
from collections import Counter
from typing import Final

from pydantic import ValidationError

from models.linguistic_models import (
    LinguisticEvidence,
    LinguisticEvidenceValidationRequest,
    LinguisticEvidenceValidationResult,
)
from models.transcription_models import (
    TranscriptSegment,
)


logger = logging.getLogger(__name__)


COMPONENT_NAME: Final[str] = (
    "linguistic_evidence_validation_tool"
)

TIMESTAMP_TOLERANCE_SECONDS: Final[float] = 0.05


def _normalize_text(
    text: str,
) -> str:
    """Normalize transcript text for controlled comparison."""

    normalized_text = (
        text.strip()
        .lower()
        .replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
    )

    normalized_text = re.sub(
        r"\s+",
        " ",
        normalized_text,
    )

    normalized_text = re.sub(
        r"[^\w\s']",
        "",
        normalized_text,
        flags=re.UNICODE,
    )

    return normalized_text.strip()


def _normalize_source_url(
    source_url: str,
) -> str:
    """Normalize a source URL for duplicate comparison."""

    return (
        source_url.strip()
        .lower()
        .rstrip("/")
    )


def _add_rejection_reason(
    *,
    rejection_reasons: dict[str, list[str]],
    evidence_id: str,
    reason: str,
) -> None:
    """Append one unique rejection reason."""

    reasons = rejection_reasons.setdefault(
        evidence_id,
        [],
    )

    if reason not in reasons:
        reasons.append(reason)


def _quoted_text_exists(
    *,
    evidence: LinguisticEvidence,
    segment: TranscriptSegment,
) -> bool:
    """Confirm quoted evidence exists in the segment."""

    normalized_quote = _normalize_text(
        evidence.transcript_text
    )

    normalized_segment = _normalize_text(
        segment.text
    )

    if not normalized_quote:
        return False

    return normalized_quote in normalized_segment


def _timestamps_inside_segment(
    *,
    evidence: LinguisticEvidence,
    segment: TranscriptSegment,
) -> bool:
    """Confirm evidence timestamps remain inside the segment."""

    return bool(
        evidence.start_seconds
        >= (
            segment.start_seconds
            - TIMESTAMP_TOLERANCE_SECONDS
        )
        and evidence.end_seconds
        <= (
            segment.end_seconds
            + TIMESTAMP_TOLERANCE_SECONDS
        )
        and evidence.end_seconds
        > evidence.start_seconds
    )

def _matching_word_interval_exists(
    *,
    evidence: LinguisticEvidence,
    segment: TranscriptSegment,
) -> bool:
    """
    Confirm evidence text and timestamps map to Agent 2 words.

    The quoted evidence is first matched as a contiguous
    normalized word sequence. Timestamps are then checked
    against that exact sequence, preventing adjacent boundary
    words from being included.
    """

    if not segment.words:
        return False

    evidence_tokens = [
        token
        for token in _normalize_text(
            evidence.transcript_text
        ).split()
        if token
    ]

    segment_word_tokens = [
        _normalize_text(word.text)
        for word in segment.words
    ]

    if not evidence_tokens:
        return False

    if (
        len(evidence_tokens)
        > len(segment_word_tokens)
    ):
        return False

    maximum_start_index = (
        len(segment_word_tokens)
        - len(evidence_tokens)
    )

    for start_index in range(
        maximum_start_index + 1
    ):
        end_index = (
            start_index
            + len(evidence_tokens)
        )

        candidate_tokens = (
            segment_word_tokens[
                start_index:end_index
            ]
        )

        if candidate_tokens != evidence_tokens:
            continue

        matched_words = segment.words[
            start_index:end_index
        ]

        if not matched_words:
            continue

        mapped_start = (
            matched_words[0].start_seconds
        )

        mapped_end = (
            matched_words[-1].end_seconds
        )

        timestamps_match = bool(
            abs(
                mapped_start
                - evidence.start_seconds
            )
            <= TIMESTAMP_TOLERANCE_SECONDS
            and abs(
                mapped_end
                - evidence.end_seconds
            )
            <= TIMESTAMP_TOLERANCE_SECONDS
        )

        if timestamps_match:
            return True

    return False

def _sources_are_valid(
    evidence: LinguisticEvidence,
) -> bool:
    """Confirm evidence has usable supporting sources."""

    if not evidence.sources:
        return False

    seen_urls: set[str] = set()

    for source in evidence.sources:
        normalized_url = _normalize_source_url(
            source.source_url
        )

        if not normalized_url:
            return False

        if not source.supported_claim.strip():
            return False

        if not source.supported_varieties:
            return False

        if source.authority_score <= 0:
            return False

        seen_urls.add(normalized_url)

    return bool(seen_urls)


def _source_varieties_support_evidence(
    evidence: LinguisticEvidence,
) -> bool:
    """Confirm sources support all evidence-level varieties."""

    source_varieties = {
        variety.strip().lower()
        for source in evidence.sources
        for variety in source.supported_varieties
        if variety.strip()
    }

    evidence_varieties = {
        variety.strip().lower()
        for variety in evidence.supported_varieties
        if variety.strip()
    }

    if not evidence_varieties:
        return False

    return evidence_varieties.issubset(
        source_varieties
    )


def _validate_reliability(
    *,
    evidence: LinguisticEvidence,
    minimum_reliability: float,
    maximum_runtime_reliability: float,
) -> list:
    """Validate evidence reliability and runtime cap."""

    reasons: list[str] = []

    if evidence.reliability < minimum_reliability:
        reasons.append(
            "Evidence reliability is below the "
            f"{minimum_reliability:.2f} minimum."
        )

    if (
        evidence.reliability
        > maximum_runtime_reliability
    ):
        reasons.append(
            "Evidence reliability exceeds the runtime "
            f"maximum of "
            f"{maximum_runtime_reliability:.2f}."
        )

    return reasons


def _find_duplicate_evidence_ids(
    evidence_items: list[LinguisticEvidence],
) -> set:
    """Find duplicated evidence identifiers."""

    counts = Counter(
        evidence.evidence_id
        for evidence in evidence_items
    )

    return {
        evidence_id
        for evidence_id, count
        in counts.items()
        if count > 1
    }


def _evidence_identity(
    evidence: LinguisticEvidence,
) -> tuple[
    str,
    str,
    str,
    tuple[str, ...],
]:
    """Return a normalized semantic evidence identity."""

    supported_varieties = tuple(
        sorted(
            variety.strip().lower()
            for variety
            in evidence.supported_varieties
            if variety.strip()
        )
    )

    return (
        evidence.evidence_type,
        evidence.segment_id,
        _normalize_text(
            evidence.transcript_text
        ),
        supported_varieties,
    )


def _find_semantic_duplicates(
    evidence_items: list[LinguisticEvidence],
) -> set:
    """Find observations representing duplicate evidence."""

    seen_identities: dict[
        tuple[
            str,
            str,
            str,
            tuple[str, ...],
        ],
        str,
    ] = {}

    duplicate_ids: set[str] = set()

    for evidence in evidence_items:
        identity = _evidence_identity(
            evidence
        )

        existing_id = seen_identities.get(
            identity
        )

        if existing_id is not None:
            duplicate_ids.add(
                evidence.evidence_id
            )
            continue

        seen_identities[identity] = (
            evidence.evidence_id
        )

    return duplicate_ids


def _validate_single_evidence(
    *,
    evidence: LinguisticEvidence,
    segments_by_id: dict[
        str,
        TranscriptSegment,
    ],
    minimum_reliability: float,
    maximum_runtime_reliability: float,
) -> list:
    """Return validation failures for one evidence item."""

    reasons: list[str] = []

    segment = segments_by_id.get(
        evidence.segment_id
    )

    if segment is None:
        return [
            (
                "The referenced transcript segment "
                "does not exist."
            )
        ]

    if not _quoted_text_exists(
        evidence=evidence,
        segment=segment,
    ):
        reasons.append(
            "The quoted evidence text does not exist "
            "in the referenced transcript segment."
        )

    if not _timestamps_inside_segment(
        evidence=evidence,
        segment=segment,
    ):
        reasons.append(
            "Evidence timestamps fall outside the "
            "referenced transcript segment."
        )

    if not _matching_word_interval_exists(
        evidence=evidence,
        segment=segment,
    ):
        reasons.append(
            "Evidence text and timestamps could not be "
            "mapped to Agent 2 word records."
        )

    if not evidence.supported_varieties:
        reasons.append(
            "Evidence does not contain a supported "
            "English variety."
        )

    if not _sources_are_valid(evidence):
        reasons.append(
            "Evidence does not contain valid "
            "authoritative-source support."
        )

    elif not _source_varieties_support_evidence(
        evidence
    ):
        reasons.append(
            "Evidence-level varieties are not supported "
            "by the attached sources."
        )

    reasons.extend(
        _validate_reliability(
            evidence=evidence,
            minimum_reliability=(
                minimum_reliability
            ),
            maximum_runtime_reliability=(
                maximum_runtime_reliability
            ),
        )
    )

    if (
        evidence.possible_transcription_error
        and evidence.reliability
        >= maximum_runtime_reliability
    ):
        reasons.append(
            "Evidence marked as a possible transcription "
            "error cannot retain maximum reliability."
        )

    if (
        evidence.is_quoted_or_scripted
        and evidence.content_context
        == "spontaneous"
    ):
        reasons.append(
            "Evidence is marked scripted or quoted, but "
            "the content context is spontaneous."
        )

    return list(
        dict.fromkeys(reasons)
    )


def _build_invalid_request_result(
    message: str,
) -> LinguisticEvidenceValidationResult:
    """Return a controlled invalid-request result."""

    return LinguisticEvidenceValidationResult(
        valid_evidence=[],
        rejected_evidence_ids=[],
        rejection_reasons={
            "__request__": [
                message,
            ],
        },
        duplicate_evidence_ids=[],
        warnings=[
            (
                "The linguistic-evidence validation "
                "request was invalid."
            )
        ],
    )


def validate_linguistic_evidence(
    request: LinguisticEvidenceValidationRequest,
) -> LinguisticEvidenceValidationResult:
    """
    Validate Agent 3 evidence deterministically.

    The tool validates:
    - transcript quotations,
    - segment references,
    - word-level timestamps,
    - source support,
    - supported regional varieties,
    - reliability thresholds,
    - duplicate evidence.
    """

    logger.info(
        "Linguistic Evidence Validation Tool started"
    )

    try:
        validated_request = (
            LinguisticEvidenceValidationRequest
            .model_validate(request)
        )

    except ValidationError as exc:
        logger.error(
            "Linguistic-evidence request validation "
            "failed: %s",
            exc,
        )

        return _build_invalid_request_result(
            "The linguistic-evidence request failed "
            f"Pydantic validation: {exc}"
        )

    segment_ids = [
        segment.segment_id
        for segment
        in validated_request.segments
    ]

    if len(segment_ids) != len(
        set(segment_ids)
    ):
        return _build_invalid_request_result(
            "Transcript segment IDs must be unique."
        )

    segments_by_id = {
        segment.segment_id: segment
        for segment
        in validated_request.segments
    }

    duplicate_id_values = (
        _find_duplicate_evidence_ids(
            validated_request.evidence
        )
    )

    semantic_duplicate_ids = (
        _find_semantic_duplicates(
            validated_request.evidence
        )
    )

    all_duplicate_ids = (
        duplicate_id_values
        | semantic_duplicate_ids
    )

    valid_evidence: list[
        LinguisticEvidence
    ] = []

    rejected_evidence_ids: list[str] = []

    rejection_reasons: dict[
        str,
        list[str],
    ] = {}

    warnings: list[str] = []

    seen_rejected_ids: set[str] = set()

    for evidence in validated_request.evidence:
        if evidence.evidence_id in all_duplicate_ids:
            _add_rejection_reason(
                rejection_reasons=(
                    rejection_reasons
                ),
                evidence_id=(
                    evidence.evidence_id
                ),
                reason=(
                    "The evidence duplicates another "
                    "linguistic observation."
                ),
            )

            if (
                evidence.evidence_id
                not in seen_rejected_ids
            ):
                rejected_evidence_ids.append(
                    evidence.evidence_id
                )

                seen_rejected_ids.add(
                    evidence.evidence_id
                )

            continue

        evidence_failures = (
            _validate_single_evidence(
                evidence=evidence,
                segments_by_id=(
                    segments_by_id
                ),
                minimum_reliability=(
                    validated_request
                    .minimum_reliability
                ),
                maximum_runtime_reliability=(
                    validated_request
                    .maximum_runtime_reliability
                ),
            )
        )

        if evidence_failures:
            for reason in evidence_failures:
                _add_rejection_reason(
                    rejection_reasons=(
                        rejection_reasons
                    ),
                    evidence_id=(
                        evidence.evidence_id
                    ),
                    reason=reason,
                )

            if (
                evidence.evidence_id
                not in seen_rejected_ids
            ):
                rejected_evidence_ids.append(
                    evidence.evidence_id
                )

                seen_rejected_ids.add(
                    evidence.evidence_id
                )

            continue

        valid_evidence.append(evidence)

    if all_duplicate_ids:
        warnings.append(
            f"{len(all_duplicate_ids)} duplicate "
            "linguistic evidence item(s) were rejected."
        )

    if rejected_evidence_ids:
        warnings.append(
            f"{len(rejected_evidence_ids)} linguistic "
            "evidence item(s) failed final validation."
        )

    if (
        validated_request.evidence
        and not valid_evidence
    ):
        warnings.append(
            "No linguistic evidence passed final "
            "validation."
        )

    result = LinguisticEvidenceValidationResult(
        valid_evidence=valid_evidence,
        rejected_evidence_ids=(
            rejected_evidence_ids
        ),
        rejection_reasons=(
            rejection_reasons
        ),
        duplicate_evidence_ids=sorted(
            all_duplicate_ids
        ),
        warnings=list(
            dict.fromkeys(warnings)
        ),
    )

    logger.info(
        "Linguistic Evidence Validation Tool completed: "
        "%s valid, %s rejected",
        len(result.valid_evidence),
        len(result.rejected_evidence_ids),
    )

    return result
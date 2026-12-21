"""Score search results by how many of the right sources they found."""

from __future__ import annotations

from .models import AnsweredQuestion, MinimalSource, StudentSearchResults


def compute_recall_at_k(
    student_results: StudentSearchResults,
    answered_questions: list[AnsweredQuestion],
    k: int,
) -> float:
    """Work out recall@k: on average, what share of each question's correct
    sources show up in its top k results.

    A result counts as finding a source if it's in the same file and overlaps
    the source's text by at least 5%.
    """

    # Nothing to check: score is 0.
    if k <= 0 or not answered_questions:
        return 0.0

    # Look up each correct answer by its question id.
    answered_by_id = {question.question_id: question for question in answered_questions}
    total_ratio = 0.0
    question_count = 0

    # Go through each question's search results.
    for result in student_results.search_results:
        # Find the correct answer; skip questions without one.
        ground_truth = answered_by_id.get(result.question_id)
        if ground_truth is None or not ground_truth.sources:
            continue
        # Count how many expected sources were found in the top k results.
        hits = 0
        for expected_source in ground_truth.sources:
            if _has_matching_source(expected_source, result.retrieved_sources[:k]):
                hits += 1
        # Share of expected sources found for this question (0 to 1).
        total_ratio += hits / len(ground_truth.sources)
        question_count += 1

    # No questions scored: score is 0.
    if question_count == 0:
        return 0.0
    # Average across all questions.
    return total_ratio / question_count


def _has_matching_source(
    expected_source: MinimalSource,
    retrieved_sources: list[MinimalSource],
) -> bool:
    """Check if any of the results overlaps the expected source enough to count."""

    # Check each retrieved source in turn.
    for source in retrieved_sources:
        # Different file: can't be a match.
        if source.file_path != expected_source.file_path:
            continue
        # Same file and the text spans overlap by at least 5%: it's a match.
        if _intersection_over_union(source, expected_source) >= 0.05:
            return True
    # No retrieved source matched.
    return False


def _intersection_over_union(left: MinimalSource, right: MinimalSource) -> float:
    """How much two text spans overlap, from 0 (not at all) to 1 (the same span)."""

    # The overlap starts at the later start and ends at the earlier end.
    intersection_start = max(left.first_character_index, right.first_character_index)
    intersection_end = min(left.last_character_index, right.last_character_index)
    # Length of the overlap (0 if the spans don't touch).
    intersection = max(0, intersection_end - intersection_start)
    # No overlap: score is 0.
    if intersection == 0:
        return 0.0
    # The combined span runs from the earlier start to the later end.
    union_start = min(left.first_character_index, right.first_character_index)
    union_end = max(left.last_character_index, right.last_character_index)
    union = union_end - union_start
    # Empty span: score is 0 (avoids dividing by 0).
    if union <= 0:
        return 0.0
    # Share of the combined span that overlaps (0 to 1).
    return intersection / union

"""The command line tool: index, search, answer and evaluate."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from fire import Fire
from tqdm import tqdm

from .evaluation import compute_recall_at_k
from .generation import generate_answer
from .indexing import build_index, load_index, search_index
from .io_utils import load_json, save_json
from .models import (
    AnsweredQuestion,
    JsonMessage,
    MinimalAnswer,
    MinimalSearchResults,
    SearchIndex,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
)

# Fire guesses each command line value's type from how it looks, not from
# the type hints, so "5" arrives as an int but "5.0" as a float and "abc" as
# text. That's why every command checks its numbers and turns text and path
# options into strings itself.
# Reading or writing files can fail with OSError (file missing, a folder
# instead of a file, no permission) or ValueError (broken JSON, data in the
# wrong shape, bad encoding). Both are shown as an error message instead of
# a crash.
FILE_ERRORS = (OSError, ValueError)


class RagCli:
    """The commands you can run, one method per command."""

    def index(
        self,
        max_chunk_size: int = 2000,
        raw_directory: str = "data/raw",
        output_directory: str = "data/processed",
    ) -> str:
        """Build the search index for the files in the raw folder."""

        error = _check_int(max_chunk_size, "max_chunk_size", minimum=1, maximum=2000)
        if error:
            return _emit_message("error", error)
        # File paths in the index are stored relative to where you run this.
        repository_root = Path.cwd()
        raw_path = _resolve(raw_directory)
        output_path = _resolve(output_directory)
        if not raw_path.is_dir():
            return _emit_message("error", f"Raw directory not found: {raw_path}")

        try:
            index = build_index(
                raw_path, output_path, int(max_chunk_size), repository_root
            )
        except FILE_ERRORS as file_error:
            return _emit_message("error", f"Indexing failed: {file_error}")
        return _emit_message(
            "ok",
            f"Indexed {index.chunk_count} chunks into {output_path.as_posix()}",
            {
                "max_chunk_size": max_chunk_size,
                "chunk_count": index.chunk_count,
            },
        )

    def search(
        self,
        query: str,
        k: int = 5,
        index_directory: str = "data/processed",
    ) -> str:
        """Find the k chunks that best match one question and print them."""

        error = _check_int(k, "k", minimum=0)
        if error:
            return _emit_message("error", error)
        index = _load_index_or_none(index_directory)
        if index is None:
            return _missing_index_message(index_directory)
        question = UnansweredQuestion(question=_as_text(query))
        payload = _search_question(question, int(k), index)
        return json.dumps(payload.model_dump(), indent=2)

    def search_dataset(
        self,
        dataset_path: str,
        k: int,
        save_directory: str,
        index_directory: str = "data/processed",
    ) -> str:
        """Search every question in a dataset and save the results as JSON."""

        error = _check_int(k, "k", minimum=0)
        if error:
            return _emit_message("error", error)
        try:
            dataset = RagDataset.model_validate(load_json(_resolve(dataset_path)))
        except FILE_ERRORS as file_error:
            return _emit_message("error", f"Failed to load dataset: {file_error}")
        index = _load_index_or_none(index_directory)
        if index is None:
            return _missing_index_message(index_directory)

        # Search with only the question, so the known answer can't help.
        search_results = [
            _search_question(_to_unanswered_question(item), int(k), index)
            for item in tqdm(dataset.rag_questions, desc="Searching", unit="question")
        ]

        # Save under the same file name as the dataset.
        student_results = StudentSearchResults(search_results=search_results, k=int(k))
        destination = _resolve(save_directory) / Path(str(dataset_path)).name
        try:
            save_json(destination, student_results.model_dump())
        except FILE_ERRORS as file_error:
            return _emit_message("error", f"Failed to save results: {file_error}")
        return _emit_message(
            "ok",
            f"Saved student_search_results to {destination.as_posix()}",
            {"question_count": len(search_results), "k": k},
        )

    def answer(
        self,
        query: str,
        k: int = 5,
        index_directory: str = "data/processed",
    ) -> str:
        """Search for one question, then have the model answer it from the results."""

        error = _check_int(k, "k", minimum=0)
        if error:
            return _emit_message("error", error)
        index = _load_index_or_none(index_directory)
        if index is None:
            return _missing_index_message(index_directory)
        question = UnansweredQuestion(question=_as_text(query))
        search_payload = _search_question(question, int(k), index)
        answer = generate_answer(
            search_payload.question,
            search_payload.retrieved_sources,
            index,
        )
        result = MinimalAnswer(**search_payload.model_dump(), answer=answer)
        return json.dumps(result.model_dump(), indent=2)

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str,
        index_directory: str = "data/processed",
    ) -> str:
        """Answer every question in a saved search results file and save the answers."""

        source_path = _resolve(student_search_results_path)
        try:
            payload = StudentSearchResults.model_validate(load_json(source_path))
        except FILE_ERRORS as file_error:
            return _emit_message(
                "error",
                f"Failed to load student search results: {file_error}",
            )
        index = _load_index_or_none(index_directory)
        if index is None:
            return _missing_index_message(index_directory)

        answers: list[MinimalAnswer] = []
        for item in tqdm(payload.search_results, desc="Answering", unit="question"):
            answer = generate_answer(item.question, item.retrieved_sources, index)
            answers.append(MinimalAnswer(**item.model_dump(), answer=answer))

        # Save under the same file name as the search results.
        result = StudentSearchResultsAndAnswer(search_results=answers, k=payload.k)
        destination = _resolve(save_directory) / source_path.name
        try:
            save_json(destination, result.model_dump())
        except FILE_ERRORS as file_error:
            return _emit_message("error", f"Failed to save answers: {file_error}")
        return _emit_message(
            "ok",
            f"Saved student_search_results_and_answer to {destination.as_posix()}",
            {"question_count": len(answers), "k": payload.k},
        )

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> str:
        """Score saved search results against a dataset with the correct sources."""

        try:
            student_results = StudentSearchResults.model_validate(
                load_json(_resolve(student_search_results_path))
            )
            dataset = RagDataset.model_validate(load_json(_resolve(dataset_path)))
        except FILE_ERRORS as file_error:
            return _emit_message("error", f"Failed to load evaluation inputs: {file_error}")

        # Only questions with known correct sources can be scored.
        answered_questions = [
            item for item in dataset.rag_questions if isinstance(item, AnsweredQuestion)
        ]
        if not answered_questions:
            return _emit_message(
                "error",
                "The dataset has no answered questions with sources to evaluate against",
            )
        # Work out recall at 1, 3, 5 and k, rounded to 4 decimal places.
        recall_summary = {
            f"recall@{value}": round(
                compute_recall_at_k(student_results, answered_questions, value),
                4,
            )
            for value in _metric_points(student_results.k)
        }
        return _emit_message(
            "ok",
            "Evaluation complete",
            {"question_count": len(answered_questions), **recall_summary},
        )


def _check_int(
    value: Any,
    name: str,
    minimum: int,
    maximum: int | None = None,
) -> str | None:
    """Return an error message if value isn't a whole number in range, else None."""

    # True and False count as ints in Python, so rule them out first.
    if isinstance(value, bool) or not isinstance(value, int):
        return f"{name} must be an integer, got {value!r}"
    if value < minimum:
        return f"{name} must be at least {minimum}, got {value}"
    if maximum is not None and value > maximum:
        return f"{name} must be at most {maximum}, got {value}"
    return None


def _as_text(value: Any) -> str:
    """Turn a command line value into text, since Fire may not give a string."""

    return "" if value is None else str(value)


def _resolve(path_value: Any) -> Path:
    """Turn a command line path into a full path, starting from where you ran it."""

    return Path.cwd() / _as_text(path_value)


def _load_index_or_none(index_directory: Any) -> SearchIndex | None:
    """Load the search index once, or return None if it is missing or broken."""

    try:
        return load_index(_resolve(index_directory))
    except FILE_ERRORS:
        return None


def _missing_index_message(index_directory: Any) -> str:
    """The error shown when there's no index, with how to build one."""

    return _emit_message(
        "error",
        f"No usable index in {_resolve(index_directory)}. "
        "Run `uv run python -m src index` first.",
    )


def _search_question(
    question: UnansweredQuestion,
    k: int,
    index: SearchIndex,
) -> MinimalSearchResults:
    """Search for one question using an index that's already loaded."""

    return MinimalSearchResults(
        question_id=question.question_id,
        question=question.question,
        retrieved_sources=search_index(index, question.question, k),
    )


def _to_unanswered_question(
    question: AnsweredQuestion | UnansweredQuestion,
) -> UnansweredQuestion:
    """Keep only the question and its id, dropping the answer and sources."""

    return UnansweredQuestion(
        question_id=question.question_id,
        question=question.question,
    )


def _emit_message(
    status: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> str:
    """Turn a status and message into the JSON the tool prints."""

    payload = JsonMessage(status=status, message=message, details=details or {})
    return payload.model_dump_json(indent=2)


def _metric_points(k: int) -> list[int]:
    """Pick which k values to report recall for: 1, 3, 5 and k itself."""

    candidates = [1, 3, 5, k]
    return sorted({value for value in candidates if value > 0})


def main() -> None:
    """Run the tool, showing a short error message instead of a crash."""

    try:
        Fire(RagCli)
    except KeyboardInterrupt:
        print(_emit_message("error", "Interrupted by user"), file=sys.stderr)
        sys.exit(130)
    # Anything else that slipped through: show a message, not a traceback.
    except Exception as error:
        print(
            _emit_message("error", f"Unexpected error: {type(error).__name__}: {error}"),
            file=sys.stderr,
        )
        sys.exit(1)

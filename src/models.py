"""Data shapes used across the RAG pipeline."""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, Field, model_validator


class MinimalSource(BaseModel):
    """A stretch of text in one file, given by its start and end character."""

    file_path: str
    first_character_index: int = Field(ge=0)
    last_character_index: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_span(self) -> "MinimalSource":
        """Make sure the span doesn't end before it starts."""

        if self.last_character_index < self.first_character_index:
            raise ValueError("last_character_index must not precede first_character_index")
        return self


class UnansweredQuestion(BaseModel):
    """A question that has no answer yet."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with its correct answer and the sources it comes from."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A set of questions, with or without answers."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """The sources found for one question."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """The sources found for one question, plus the answer given."""

    answer: str


class StudentSearchResults(BaseModel):
    """Search results for many questions, using the top k sources each."""

    search_results: list[MinimalSearchResults]
    k: int = Field(ge=0)


class StudentSearchResultsAndAnswer(BaseModel):
    """Answers for many questions, using the top k sources each."""

    search_results: list[MinimalAnswer]
    k: int = Field(ge=0)


class IndexedChunk(BaseModel):
    """One piece of a file saved in the index, with its word counts."""

    file_path: str
    first_character_index: int
    last_character_index: int
    text: str
    token_counts: dict[str, int]
    token_total: int = Field(default=0, ge=0)


class SearchIndex(BaseModel):
    """Everything needed to search the files: the chunks and their word stats."""

    max_chunk_size: int = Field(gt=0)
    chunk_count: int = Field(ge=0)
    average_chunk_length: float = Field(default=0.0, ge=0.0)
    document_frequencies: dict[str, int]
    chunks: list[IndexedChunk]


class JsonMessage(BaseModel):
    """A status message printed by the command line tool."""

    status: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)

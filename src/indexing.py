"""Index building and BM25 lexical retrieval helpers."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from .chunking import chunk_content
from .io_utils import ensure_directory
from .models import IndexedChunk, MinimalSource, PersistedIndex

TOKEN_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Splits identifiers on underscores and lower-to-upper camelCase boundaries.
SUBWORD_SPLIT_PATTERN = re.compile(r"_|(?<=[a-z0-9])(?=[A-Z])")
TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".txt",
    ".rst",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
}
# How many times the file path tokens are added to each chunk's counts.
PATH_TOKEN_WEIGHT = 2
# Standard BM25 parameters: term-frequency saturation and length normalisation.
BM25_K1 = 1.2
BM25_B = 0.75


def build_index(
    raw_directory: Path,
    output_directory: Path,
    max_chunk_size: int,
    repository_root: Path,
) -> PersistedIndex:
    """Build and persist a lexical index for supported files.

    Each chunk stores its own token counts plus the tokens of its file path,
    because questions often name the module (e.g. "fused batched MoE") rather
    than words that appear in the chunk body.
    """

    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be greater than zero")
    ensure_directory(output_directory)
    indexed_chunks: list[IndexedChunk] = []
    document_frequencies: Counter[str] = Counter()

    files = sorted(
        (
            path
            for path in raw_directory.rglob("*")
            if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES
        ),
        key=lambda path: path.as_posix(),
    )

    for path in tqdm(files, desc="Indexing", unit="file"):
        # Read the file; skip it if it can't be opened or isn't UTF-8 text.
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        # Path relative to the repo root; use the full path if it's outside.
        try:
            relative_path = path.relative_to(repository_root).as_posix()
        except ValueError:
            relative_path = path.as_posix()
        # Words from the file path, added to every chunk of this file.
        path_tokens = _path_tokens(path, raw_directory)
        for chunk in chunk_content(content, path.suffix.lower(), max_chunk_size):
            # Chunk has no words (blank or symbols only): skip it.
            body_tokens = _tokenize(chunk.text)
            if not body_tokens:
                continue
            # How many times each word appears, plus the boosted path words.
            token_counts = Counter(body_tokens)
            for token in path_tokens:
                token_counts[token] += PATH_TOKEN_WEIGHT
            # Count each word once per chunk, for how rare it is overall.
            document_frequencies.update(token_counts.keys())
            indexed_chunks.append(
                IndexedChunk(
                    file_path=relative_path,
                    first_character_index=chunk.start,
                    last_character_index=chunk.end,
                    text=chunk.text,
                    token_counts=dict(token_counts),
                    token_total=sum(token_counts.values()),
                )
            )

    # Total words across all chunks, used for the average chunk length.
    total_tokens = sum(chunk.token_total for chunk in indexed_chunks)
    persisted_index = PersistedIndex(
        max_chunk_size=max_chunk_size,
        chunk_count=len(indexed_chunks),
        average_chunk_length=total_tokens / max(len(indexed_chunks), 1),
        document_frequencies=dict(document_frequencies),
        chunks=indexed_chunks,
    )
    # Save the index to disk as JSON.
    index_path = output_directory / "index.json"
    index_path.write_text(persisted_index.model_dump_json(), encoding="utf-8")
    return persisted_index


def load_index(index_directory: Path) -> PersistedIndex:
    """Load a persisted lexical index from disk."""

    index_path = index_directory / "index.json"
    return PersistedIndex.model_validate_json(index_path.read_text(encoding="utf-8"))


def search_index(index: PersistedIndex, query: str, k: int) -> list[MinimalSource]:
    """Return the top-k chunks ranked by their BM25 score for the query."""

    if not query.strip() or k <= 0:
        return []
    query_terms = set(_tokenize(query))
    if not query_terms:
        return []

    total_chunks = max(index.chunk_count, len(index.chunks), 1)
    average_length = index.average_chunk_length or _average_length(index)
    idf_by_term = {
        term: _idf(index.document_frequencies.get(term, 0), total_chunks)
        for term in query_terms
    }
    scored_sources: list[tuple[float, MinimalSource]] = []

    for chunk in index.chunks:
        chunk_length = chunk.token_total or sum(chunk.token_counts.values())
        score = _score_chunk(chunk.token_counts, chunk_length, average_length, idf_by_term)
        if score <= 0:
            continue
        scored_sources.append(
            (
                score,
                MinimalSource(
                    file_path=chunk.file_path,
                    first_character_index=chunk.first_character_index,
                    last_character_index=chunk.last_character_index,
                ),
            )
        )

    scored_sources.sort(
        key=lambda item: (
            -item[0],
            item[1].file_path,
            item[1].first_character_index,
        )
    )
    return [source for _, source in scored_sources[:k]]


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase identifiers plus their sub-words.

    ``set_api_key`` yields ``set_api_key``, ``set``, ``api`` and ``key``;
    ``AutoTokenizer`` yields ``autotokenizer``, ``auto`` and
    ``tokenizer``. Keeping the whole identifier preserves exact matches,
    while the parts let paraphrased questions match too.
    """

    tokens: list[str] = []
    for match in TOKEN_PATTERN.finditer(text):
        word = match.group(0)
        tokens.append(word.lower())
        parts = [part for part in SUBWORD_SPLIT_PATTERN.split(word) if part]
        if len(parts) > 1:
            tokens.extend(part.lower() for part in parts)
    return tokens


def _path_tokens(path: Path, raw_directory: Path) -> list[str]:
    """Tokenize a file path relative to the raw corpus directory."""

    try:
        relative = path.relative_to(raw_directory).as_posix()
    except ValueError:
        relative = path.as_posix()
    return _tokenize(relative.replace("/", " ").replace(".", " "))


def _average_length(index: PersistedIndex) -> float:
    """Compute the mean chunk length for indexes saved without it."""

    if not index.chunks:
        return 1.0
    total = sum(
        chunk.token_total or sum(chunk.token_counts.values()) for chunk in index.chunks
    )
    return max(total / len(index.chunks), 1.0)


def _idf(document_frequency: int, total_chunks: int) -> float:
    """Compute the BM25 inverse document frequency (always positive)."""

    return math.log(
        1.0 + (total_chunks - document_frequency + 0.5) / (document_frequency + 0.5)
    )


def _score_chunk(
    chunk_counts: dict[str, int],
    chunk_length: int,
    average_length: float,
    idf_by_term: dict[str, float],
) -> float:
    """Compute the BM25 score of one chunk for the query terms."""

    # How long this chunk is compared to the average (1.0 = average).
    length_ratio = chunk_length / average_length if average_length > 0 else 1.0
    # Length penalty: longer chunks get a bigger value, so a lower score.
    normaliser = BM25_K1 * (1.0 - BM25_B + BM25_B * length_ratio)
    score = 0.0
    # Go through each query word and its weight (rare words weigh more).
    for term, idf in idf_by_term.items():
        # How many times the word appears in this chunk.
        term_frequency = chunk_counts.get(term, 0)
        # Word not in the chunk: adds nothing.
        if term_frequency == 0:
            continue
        # Add the word's score: more repeats help, but less each time.
        score += idf * term_frequency * (BM25_K1 + 1.0) / (term_frequency + normaliser)
    # Higher score = better match.
    return score

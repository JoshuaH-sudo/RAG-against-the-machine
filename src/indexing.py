"""Build the search index and find the chunks that best match a question."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from .chunking import chunk_content
from .io_utils import ensure_directory
from .models import IndexedChunk, MinimalSource, SearchIndex

# A word: a letter or _ followed by letters, digits or _ (like a Python name).
TOKEN_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Where to split a name into parts: at _ and where a capital follows a
# lowercase letter or digit (set_api_key -> set, api, key).
SUBWORD_SPLIT_PATTERN = re.compile(r"_|(?<=[a-z0-9])(?=[A-Z])")
# The file types that get indexed; everything else is skipped.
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
# How many extra times each word from the file path is counted in a chunk.
PATH_TOKEN_WEIGHT = 2
# BM25 ("Best Matching 25", a standard formula for ranking text against a
# search) is how chunks are scored. These are its usual settings.
# K1: how quickly repeats of a word stop helping.
# B: how much longer chunks are held back (0 = not at all, 1 = fully).
BM25_K1 = 1.2
BM25_B = 0.75


def build_index(
    raw_directory: Path,
    output_directory: Path,
    max_chunk_size: int,
    repository_root: Path,
) -> SearchIndex:
    """Split the supported files into chunks and build a search index from them.

    Each chunk also counts the words in its file path, because questions
    often name the module (e.g. "fused batched MoE") rather than words that
    appear in the chunk itself.
    """

    # A size of 0 or less would never finish splitting.
    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be greater than zero")
    ensure_directory(output_directory)
    indexed_chunks: list[IndexedChunk] = []
    document_frequencies: Counter[str] = Counter()

    # Every supported file under the raw folder, in a fixed order so the
    # index comes out the same each time.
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
    index = SearchIndex(
        max_chunk_size=max_chunk_size,
        chunk_count=len(indexed_chunks),
        average_chunk_length=total_tokens / max(len(indexed_chunks), 1),
        document_frequencies=dict(document_frequencies),
        chunks=indexed_chunks,
    )
    # Write the index to index.json so searches can reuse it.
    index_path = output_directory / "index.json"
    index_path.write_text(index.model_dump_json(), encoding="utf-8")
    return index


def load_index(index_directory: Path) -> SearchIndex:
    """Load the search index that build_index wrote."""

    index_path = index_directory / "index.json"
    return SearchIndex.model_validate_json(index_path.read_text(encoding="utf-8"))


def search_index(index: SearchIndex, query: str, k: int) -> list[MinimalSource]:
    """Find the k chunks that best match the question, best first."""

    # Blank question or k of 0: nothing to look for.
    if not query.strip() or k <= 0:
        return []
    # The question's words, each counted once. No words: nothing to match.
    query_terms = set(_tokenize(query))
    if not query_terms:
        return []

    total_chunks = max(index.chunk_count, len(index.chunks), 1)
    average_length = index.average_chunk_length or _average_length(index)
    # How much each question word is worth: rare words are worth more.
    idf_by_term = {
        term: _idf(index.document_frequencies.get(term, 0), total_chunks)
        for term in query_terms
    }
    scored_sources: list[tuple[float, MinimalSource]] = []

    # Score every chunk, keeping only those that share a word with the question.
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

    # Best score first. Ties go to the earlier file, then the earlier position,
    # so the same question always gives the same order.
    scored_sources.sort(
        key=lambda item: (
            -item[0],
            item[1].file_path,
            item[1].first_character_index,
        )
    )
    return [source for _, source in scored_sources[:k]]


def _tokenize(text: str) -> list[str]:
    """Break text into lowercase words, plus the parts of longer names.

    ``set_api_key`` gives ``set_api_key``, ``set``, ``api`` and ``key``;
    ``AutoTokenizer`` gives ``autotokenizer``, ``auto`` and ``tokenizer``.
    Keeping the whole name lets exact names match, and the parts let
    questions that word things differently match too.
    """

    tokens: list[str] = []
    for match in TOKEN_PATTERN.finditer(text):
        # Keep the whole word...
        word = match.group(0)
        tokens.append(word.lower())
        # ...and its parts too, if it splits into more than one.
        parts = [part for part in SUBWORD_SPLIT_PATTERN.split(word) if part]
        if len(parts) > 1:
            tokens.extend(part.lower() for part in parts)
    return tokens


def _path_tokens(path: Path, raw_directory: Path) -> list[str]:
    """Get the words in a file's path, starting from the raw folder."""

    # Use the path inside the raw folder; use the full path if it's outside.
    try:
        relative = path.relative_to(raw_directory).as_posix()
    except ValueError:
        relative = path.as_posix()
    # Treat / and . as spaces so folder names and the extension become words.
    return _tokenize(relative.replace("/", " ").replace(".", " "))


def _average_length(index: SearchIndex) -> float:
    """Work out the average chunk length, for older indexes that don't store it."""

    # No chunks: use 1 so nothing divides by 0.
    if not index.chunks:
        return 1.0
    total = sum(
        chunk.token_total or sum(chunk.token_counts.values()) for chunk in index.chunks
    )
    return max(total / len(index.chunks), 1.0)


def _idf(document_frequency: int, total_chunks: int) -> float:
    """How much a word is worth: the fewer chunks it's in, the more it's worth.

    Never goes below 0, even for words found in every chunk.
    """

    # The standard BM25 IDF (inverse document frequency: rarer words score
    # higher), as used by the Lucene search library. The 0.5s are smoothing:
    # they stop a division by zero or a log of zero for words in no chunk or
    # every chunk. The 1.0 + keeps the result above 0 for words in over half
    # the chunks.
    return math.log(
        1.0 + (total_chunks - document_frequency + 0.5) / (document_frequency + 0.5)
    )


def _score_chunk(
    chunk_counts: dict[str, int],
    chunk_length: int,
    average_length: float,
    idf_by_term: dict[str, float],
) -> float:
    """Score how well one chunk matches the question's words (BM25)."""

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

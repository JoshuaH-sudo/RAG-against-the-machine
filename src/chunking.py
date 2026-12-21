"""Split Python, Markdown and text files into small pieces for searching."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    """A piece of a file, with where it starts and ends in that file."""

    start: int
    end: int
    text: str


def chunk_content(content: str, suffix: str, max_chunk_size: int) -> list[TextChunk]:
    """Split a file's text into pieces no longer than max_chunk_size.

    Python files are split at functions and classes, other files at blank
    lines and headings.
    """

    # A size of 0 or less would never finish.
    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be greater than zero")
    # Empty file: nothing to split.
    if not content:
        return []
    # Pick how to split based on the file type.
    if suffix == ".py":
        return _chunk_python(content, max_chunk_size)
    return _chunk_text(content, max_chunk_size)


def _chunk_python(content: str, max_chunk_size: int) -> list[TextChunk]:
    """Split Python code so each function or class starts a new piece."""

    blocks: list[TextChunk] = []
    current_start = 0
    lines = content.splitlines(keepends=True)
    # Where the current line starts in the file.
    offset = 0

    for index, line in enumerate(lines):
        # A new piece starts at an unindented def, class or async def
        # (not on the first line, since nothing comes before it).
        stripped = line.lstrip()
        is_boundary = (
            index > 0
            and not line.startswith((" ", "\t"))
            and stripped.startswith(("def ", "class ", "async def "))
        )
        # Close off everything since the last split, cutting it down if too long.
        if is_boundary and offset > current_start:
            blocks.extend(_split_large_chunk(content, current_start, offset, max_chunk_size))
            current_start = offset
        offset += len(line)

    # Add whatever is left after the last split.
    if current_start < len(content):
        blocks.extend(_split_large_chunk(content, current_start, len(content), max_chunk_size))
    return blocks


def _chunk_text(content: str, max_chunk_size: int) -> list[TextChunk]:
    """Split text at blank lines or headings where possible."""

    # Good places to split, best first: after a blank line, then before a
    # heading. The number is where to cut, counted from the start of the match:
    # a heading is cut right after the newline so the whole "## Title" moves
    # to the next piece. "\n#" covers every heading level.
    separators = [("\n\n", 2), ("\n#", 1)]
    chunks: list[TextChunk] = []
    start = 0

    while start < len(content):
        # The furthest this piece can reach.
        stop = min(start + max_chunk_size, len(content))
        boundary = stop
        # Not at the end yet: end the piece at the last good split point
        # before the limit, if there is one.
        if stop < len(content):
            for separator, cut in separators:
                candidate = content.rfind(separator, start, stop)
                if candidate > start:
                    boundary = candidate + cut
                    break
        # No good split point found: just cut at the limit.
        if boundary <= start:
            boundary = stop
        chunks.append(TextChunk(start=start, end=boundary, text=content[start:boundary]))
        # The next piece starts where this one ended.
        start = boundary
    return chunks


def _split_large_chunk(
    content: str,
    start: int,
    end: int,
    max_chunk_size: int,
) -> list[TextChunk]:
    """Cut a piece that's too long into pieces of at most max_chunk_size."""

    chunks: list[TextChunk] = []
    current = start
    # Take max_chunk_size characters at a time until the end.
    while current < end:
        stop = min(current + max_chunk_size, end)
        chunks.append(TextChunk(start=current, end=stop, text=content[current:stop]))
        current = stop
    return chunks

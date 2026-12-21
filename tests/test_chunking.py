"""Tests for splitting files into chunks."""

import unittest

from src.chunking import chunk_content


class ChunkTextTests(unittest.TestCase):
    """Check where Markdown and text files get split."""

    def test_heading_starts_the_next_chunk(self) -> None:
        """A heading should move whole to the next chunk, not be cut after its #."""

        content = "Intro text here.\n## Setup\nInstall it."
        chunks = chunk_content(content, ".md", max_chunk_size=30)

        self.assertEqual(chunks[0].text, "Intro text here.\n")
        self.assertTrue(chunks[1].text.startswith("## Setup"))

    def test_blank_line_is_preferred_over_heading(self) -> None:
        """A blank line should be used as the split point before a heading is."""

        content = "First paragraph.\n\nSecond one.\n# Title\nMore text after."
        chunks = chunk_content(content, ".md", max_chunk_size=40)

        self.assertEqual(chunks[0].text, "First paragraph.\n\n")

    def test_chunks_cover_the_whole_file_in_order(self) -> None:
        """Joining the chunks back together should give the original text."""

        content = "# A\nSome text.\n\n## B\nMore text.\n### C\nEven more text here."
        chunks = chunk_content(content, ".md", max_chunk_size=20)

        self.assertEqual("".join(chunk.text for chunk in chunks), content)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 20)
            self.assertEqual(content[chunk.start:chunk.end], chunk.text)


if __name__ == "__main__":
    unittest.main()

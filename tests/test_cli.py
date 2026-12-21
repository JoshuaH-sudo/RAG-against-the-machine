"""Tests for CLI input validation and error handling."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from src.cli import RagCli


class CliErrorHandlingTests(unittest.TestCase):
    """Bad input must produce an error message, never an exception."""

    def setUp(self) -> None:
        """Create a CLI instance for each test."""

        self.cli = RagCli()

    def _status(self, output: str) -> str:
        """Return the status field of a JSON CLI message."""

        return str(json.loads(output)["status"])

    def test_non_integer_k_is_rejected(self) -> None:
        """Fire passes strings, floats and bools through; all must be rejected."""

        bad_values: tuple[Any, ...] = ("abc", 2.5, True, -1)
        for bad_k in bad_values:
            with self.subTest(k=bad_k):
                self.assertEqual(self._status(self.cli.search("query", k=bad_k)), "error")

    def test_invalid_chunk_size_is_rejected(self) -> None:
        """Chunk sizes outside 1..2000 must be rejected before indexing."""

        bad_sizes: tuple[Any, ...] = ("abc", 0, 2001)
        for bad_size in bad_sizes:
            with self.subTest(max_chunk_size=bad_size):
                self.assertEqual(
                    self._status(self.cli.index(max_chunk_size=bad_size)),
                    "error",
                )

    def test_directory_or_malformed_dataset_is_reported(self) -> None:
        """A directory or invalid JSON as dataset_path must not raise."""

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            malformed = root / "bad.json"
            malformed.write_text("{bad", encoding="utf-8")

            for dataset_path in (str(root), str(malformed)):
                with self.subTest(dataset_path=dataset_path):
                    output = self.cli.search_dataset(dataset_path, 5, str(root / "out"))
                    self.assertEqual(self._status(output), "error")

    def test_missing_index_is_reported(self) -> None:
        """Searching without an index must explain how to build one."""

        with TemporaryDirectory() as temporary_directory:
            output = self.cli.search("query", k=5, index_directory=temporary_directory)
            self.assertEqual(self._status(output), "error")


if __name__ == "__main__":
    unittest.main()

*This project has been created as part of the 42 curriculum by jhoban.*

# RAG-against-the-machine

## Description
This repository implements the 42 Berlin **RAG against the machine** subject: a Retrieval-Augmented Generation system that answers questions about the vLLM codebase. It indexes the repository, retrieves the most relevant source snippets for a question with BM25, and generates a grounded answer from those snippets with the local `Qwen/Qwen3-0.6B` model.

The project includes the mandatory repository layout, pydantic data models, a Python Fire CLI, BM25 lexical indexing and retrieval, local Qwen answer generation, and a local recall@k evaluator that matches the official moulinette.

## Instructions
### Prerequisites
- Python 3.10+
- [uv](https://docs.astral.sh/uv/)

### Installation
```bash
make install
```

### Core commands
```bash
uv run python -m src index --max_chunk_size=2000
uv run python -m src search "How is the OpenAI server configured?" --k=5
uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions
uv run python -m src answer "How is the OpenAI server configured?" --k=5
uv run python -m src answer_dataset \
  --student_search_results_path=data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory=data/output/search_results_and_answer/UnansweredQuestions
uv run python -m src evaluate \
  --student_search_results_path=data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path=data/datasets/AnsweredQuestions/dataset_docs_public.json
```

### Development helpers
```bash
make lint
make test
make clean
```

## System architecture
The project follows the mandatory pipeline split:
1. **Indexing** (`src/indexing.py`) reads text-like files from `data/raw/`, chunks them, tokenizes them, and writes a search index to `data/processed/`.
2. **Retrieval** (`src/indexing.py`) loads the search index once per command and ranks chunks with BM25.
3. **Answer generation** (`src/generation.py`) reconstructs retrieved chunks into a bounded prompt and loads `Qwen/Qwen3-0.6B` through Transformers the first time an answer is needed, then reuses it. If the model weights are unavailable, it returns an explicit grounded-generation error instead of inventing an answer.
4. **Evaluation** (`src/evaluation.py`) computes recall@k with the same same-file plus overlapping-span rule described in the subject.
5. **CLI orchestration** (`src/cli.py`) exposes all required subject commands through Python Fire.

## Chunking strategy
Two chunking paths are included:
- **Python files** are split around top-level `def`, `class`, and `async def` boundaries when possible, with hard fallback splitting for oversized blocks.
- **Markdown/text files** are split around paragraph and heading boundaries when possible, again with a bounded fallback split.

All chunks are capped by `--max_chunk_size`, matching the subject’s 2000-character retrieval limit.

## Retrieval method
Retrieval is lexical and uses **BM25** (`k1 = 1.2`, `b = 0.75`):

- **Tokenization**: identifiers and words are lowercased. Each `snake_case` or `CamelCase` identifier is kept whole *and* split into its parts, so `set_api_key` yields `set_api_key`, `set`, `api` and `key`, and `AutoTokenizer` yields `autotokenizer`, `auto` and `tokenizer`. The whole identifier preserves exact matches; the parts let paraphrased questions match.
- **File path tokens**: the words of each file's path (relative to `data/raw/`) are added to every chunk of that file, counted twice. Code questions often name the module ("the fused batched MoE layer") rather than words that appear in the chunk body.
- **Scoring**: for each query term, BM25 multiplies the term's inverse document frequency by a saturated term frequency normalised by chunk length. Chunk lengths and the average chunk length are stored in the index, so a query only scans the precomputed counts.
- **Ranking**: chunks are sorted by score, ties broken by file path then start offset, and the top `k` are returned as `MinimalSource` spans of at most 2000 characters.

## Performance analysis
Measured on the public datasets with the official moulinette (`--k 10 --max_context_length 2000`), with `--max_chunk_size 2000`, on an Apple Silicon Mac. The local `evaluate` command reports the same values.

**Recall@k**

| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Required @5 |
|---|---|---|---|---|---|
| Docs (100 questions) | 60.0% | 80.0% | **84.0%** | 88.0% | 80% |
| Code (99 questions) | 51.5% | 75.8% | **82.8%** | 87.9% | 50% |

**Speed**

| Step | Measured | Limit |
|---|---|---|
| Indexing the whole corpus (18,125 chunks) | ~4 s | 5 min |
| `search_dataset`, docs (100 questions) | ~8 s | 90 s for 200 |
| `search_dataset`, code (99 questions) | ~8 s | 90 s for 200 |

**Effect of the retrieval changes**

The first version used plain TF-IDF without path tokens or identifier splitting:

| Version | Docs recall@5 | Code recall@5 |
|---|---|---|
| TF-IDF, whole identifiers only | 78.0% | 22.2% |
| BM25 + path tokens + identifier splitting | 84.0% | 82.8% |

The gain on code questions comes mostly from the path tokens and identifier splitting; BM25's length normalisation helps both datasets by no longer favouring long chunks.

## Design decisions
- **uv** is used as the package manager to match the subject and evaluator expectations.
- **pydantic** defines the required exchange formats to keep file I/O and CLI payloads validated.
- **Python Fire** provides the mandatory CLI surface with minimal boilerplate.
- **tqdm** is used in dataset and indexing loops so long-running commands show progress.
- The Qwen model is loaded only the first time an answer is needed, so indexing and retrieval never load the weights; an unloadable model produces an explicit error in the answer field rather than an invented answer.

## Challenges faced
- **Low recall on code questions (22.2% recall@5).** Comparing expected and retrieved sources showed that 70 of the 99 expected code files were not even in the top 5. Questions named modules ("fused batched MoE layer", "triton_flash_attention module") whose names appear in the file path or as `snake_case` identifiers, which the first tokenizer kept as single tokens and never matched. Adding file path tokens and splitting identifiers into parts, together with switching to BM25, raised code recall@5 to 82.8%.
- **Slow dataset search.** The first version reloaded and revalidated the whole index for every question (~25 s per 100 questions). Loading it once per command brought this down to ~5.5 s (~8 s now that every command also imports torch and Transformers at startup).
- **CLI robustness.** Python Fire passes values through as whatever type they parse to, so `--k=abc` reached the code as a string and crashed. Every numeric option is now validated, all file reads and writes report errors instead of raising, and `main()` has a last-resort handler so a traceback is never shown.
- **Linting the corpus.** Once vLLM was extracted into `data/raw/`, `flake8 .` and `mypy .` scanned its sources. `data/raw` and `.venv` are excluded in `.flake8` and `pyproject.toml`.

## Example usage
A minimal local smoke test flow looks like this:
```bash
uv run python -m src index --max_chunk_size=500
uv run python -m src search "tokenization" --k=3
uv run python -m src answer "tokenization" --k=3
```

## Resources
- 42 subject PDF: *RAG against the machine*
- Python Fire: https://google.github.io/python-fire/
- Pydantic: https://docs.pydantic.dev/
- tqdm: https://tqdm.github.io/
- uv: https://docs.astral.sh/uv/
- Introduction to TF-IDF: https://en.wikipedia.org/wiki/Tf%E2%80%93idf
- Okapi BM25: https://en.wikipedia.org/wiki/Okapi_BM25
- Understanding TF-IDF and BM25: https://kmwllc.com/index.php/2020/03/20/understanding-tf-idf-and-bm-25/

### How AI was used
AI was used to help translate the subject requirements into a repository scaffold, including the initial CLI layout, data-model wiring, documentation structure, and agent working guidelines. AI was also used to check the project against the subject, to diagnose the low code recall by comparing expected and retrieved sources, to implement the BM25 scoring, path tokens and identifier splitting, and to harden the CLI against invalid input. The generated code and docs were then reviewed, adjusted, and validated locally (lint, unit tests and the official moulinette) so the repository remains understandable and easy to extend manually.

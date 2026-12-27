# Document search agent

I built a retrieval-augmented generation (RAG) agent that answers questions across 37 physics documents. It searches 3,241 passages, reads the surrounding pages and cites its sources.

I checked how often the first result contained the evidence needed to answer a question. Reranking improved that result from **19 to 20 of 26 questions**.

## Pipeline

```
Question
    ↓
[BM25]  — retrieve top-100 candidate chunks by keyword overlap
    ↓
[ZeroEntropy Reranker (zerank-2)]  — score up to 50 candidates and keep 10
    ↓
[Expand Context]  — add all chunks from prev/next page of each hit
    ↓
[LLM (Gemini / OpenAI)]  — generate answer with source citations
    ↓
Answer
```

## Eval Results

I counted a match when the first passage came from the expected document and one of the accepted pages.

| Questions | Keyword search | After reranking |
|---|---|---|
| Factual | [11 of 17](evals/results_easy_keyword.json) | [14 of 17](evals/results_easy_rerank.json) |
| Harder | [8 of 9](evals/results_hard_keyword.json) | [6 of 9](evals/results_hard_rerank_top10.json) |

Keyword search found a matching page in the first five results for all 26 questions. After reranking, one matching page fell to sixth place on a harder question. These tests measure page retrieval. I did not score the generated answers.

## Files

| File | Description |
|---|---|
| `build_cache.py` | Extracts PDF text, splits into 800-char chunks (200 overlap) → `corpus.json` |
| `retrieval.py` | Shared BM25 utilities: `load_corpus`, `build_bm25`, `tokenize`, `search`, `is_hit` |
| `eval_keyword.py` | BM25-only retrieval eval — checks if correct page is in top-k |
| `rerank.py` | ZeroEntropy API reranker — scores `(query, chunk)` pairs, returns top-k |
| `eval_rerank.py` | Two-stage eval: BM25 → rerank |
| `answer.py` | Full pipeline: BM25 → rerank → expand context → LLM answer |
| `corpus.json` | Pre-built chunk index (3,241 chunks from 37 PDFs) |
| `evals/easy.csv` | 17 factual questions with source PDF + page |
| `evals/hard.csv` | 9 harder questions with source PDF + page |

## Setup

```bash
uv sync
```

Required env vars in `.env`:

| Key | Used by |
|---|---|
| `ZEROENTROPY_API_KEY` | `rerank.py` |
| `GEMINI_API_KEY` | `answer.py` (default provider) |
| `OPENAI_API_KEY` | `answer.py` (optional) |

## Usage

### Build the corpus

```bash
uv run python build_cache.py --force
```

| Argument | Default | Description |
|---|---|---|
| `--input` | `input/` | Directory to scan for PDFs (recursive) |
| `--output` | `corpus.json` | Output path |
| `--force` | off | Overwrite existing `corpus.json` |

### Run evals

```bash
uv run python eval_keyword.py --file evals/easy.csv
uv run python eval_rerank.py --file evals/hard.csv
```

| Argument | Default | Description |
|---|---|---|
| `--file` | `evals/easy.csv` | Eval CSV |
| `--out` | auto | Output JSON path |
| `--retrieval_k` | `100` | BM25 candidate pool |
| `--topk` | `5` / `10` | Final chunks returned |

### Ask a question

Edit `query.txt` with your question, then run:

```bash
uv run python answer.py
```

Or pass the query directly:

```bash
uv run python answer.py --query "What is Coulomb's law?"
uv run python answer.py --query "What is Coulomb's law?" --provider openai
```

| Argument | Default | Description |
|---|---|---|
| `--query` | `query.txt` | Question to answer (overrides `query.txt`) |
| `--topk` | `10` | Reranked chunks passed to expand + LLM |
| `--retrieval_k` | `100` | BM25 candidate pool |
| `--provider` | `gemini` | `gemini` or `openai` |

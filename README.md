# Enterprise Data Copilot

A local agentic RAG assistant over **unstructured** SEC 10-K filings (12 filings: Walmart, Target,
Costco, Home Depot, Lowe's, and Best Buy, two fiscal years each) and a **structured DuckDB
warehouse** (SEC XBRL annual financials for those six retailers since fiscal 2020, plus the UCI
Online Retail II transaction lines from Dec 2009 to Dec 2011).

A LangGraph workflow rewrites follow-ups, routes each question across hybrid document retrieval and
DuckDB text-to-SQL, synthesizes a cited answer (or refuses when evidence is missing), and checks
that numbers in the answer can be traced to the sources. Local LLM inference runs on Apple-silicon
macOS via MLX with no external API keys.

![Streamlit chat UI answering a hybrid question](docs/streamlit_ui.png)

*Example hybrid question in the Streamlit UI showing the route, latency, token count, and generated
SQL.*

## How it works

```
question ─► rewrite (uses up to the last 6 chat turns → standalone question)
         ─► route (LLM proposes doc | sql | hybrid | none; advisory overrides:
                   in-scope "none" → "doc", "sql" → "hybrid")
               ├─ doc ──► metadata filters → FAISS HNSW + BM25 → RRF → cross-encoder rerank
               ├─ sql ──► text-to-SQL → static validation → per-role in-memory DuckDB (up to 3 tries)
               └─ hybrid ► retrieve then SQL
         ─► synthesize (cited [n] / [SQL] answer, or exact refusal) ─► numeric grounding check
```

### Stack

| Layer | Implementation |
|---|---|
| LLM | `mlx-community/Qwen2.5-7B-Instruct-4bit` via `mlx-lm` (lazy-imported), temperature 0 |
| Embeddings / rerank | `BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2` (`sentence-transformers`) |
| Vector + lexical search | FAISS HNSW (`M=32`, `efSearch=128`), `rank_bm25`, reciprocal rank fusion (`RRF_K=60`) |
| Warehouse | DuckDB (`financials` from SEC XBRL, `online_retail` from UCI Online Retail II) |
| Orchestration | LangGraph `StateGraph` (`copilot/graph.py`) |
| Serving | FastAPI (`app/api.py`: `/health`, `/ask`, thread-locked `logs/requests.jsonl`), Streamlit (`app/ui.py`) |

### Design notes

- **Chunking (`copilot/ingest.py`).** Parses 10-K HTML (skipping Item 8 financial tables and Items
  10–16), flattens tables to `a | b` rows, and builds two chunk sets: `fixed` (220-word windows,
  40-word overlap) and `semantic` (splits where adjacent-paragraph cosine similarity falls in the
  bottom 20%). Each chunk is indexed with a contextual header naming the company, fiscal year, and
  10-K item.
- **Embedding cache (`copilot/index.py`).** Dense embeddings are cached in
  `data/processed/emb_{strategy}.npy` alongside a SHA-256 content digest (`emb_{strategy}.sha256`)
  covering `EMBED_MODEL` and `chunks_{strategy}.jsonl`, so edits with the same row count invalidate
  the cache. Cold-start index builds and cache writes are thread-locked and written via temp files
  in `data/processed/` before atomic `os.replace()`.
- **Metadata filters (`copilot/index.py`).** Questions are parsed for company names/aliases,
  case-sensitive tickers, and fiscal years (`extract_filters`).
- **Access control (`app/api.py`, `copilot/index.py`, `copilot/sql_agent.py`).** The `X-User`
  header selects a demo role (`analyst` sees all tickers; `home-improvement` sees `HD`, `LOW`;
  `general-merch` sees `WMT`, `TGT`, `COST`, `BBY`). Allowed tickers filter both retrieved chunks
  and materialized per-role DuckDB tables in `:memory:` (after which the source warehouse is
  detached), so aggregates, aliased columns, filtered `SELECT`s, and catalog queries cannot leak
  disallowed companies.
- **SQL safety (`copilot/sql_agent.py`).** `validate()` lexes single-quoted strings and
  double-quoted identifiers together, allows only a single `SELECT`/`WITH` statement, and rejects
  SQL comments (`--`, `/* */`), backslash/dollar/backtick quotes, unterminated quotes,
  write/DDL/admin/inspection keywords (`SHOW`, `DESCRIBE`/`DESC`, `SUMMARIZE`, `TABLE`, etc.),
  external file/catalog functions (`read_*`, `glob`, `information_schema`, `duckdb_*`), table
  functions, replacement scans, schema-qualified table names (including parenthesized and
  comma-joined references), and non-allowlisted tables. `connect()` attaches the warehouse
  `READ_ONLY` inside an isolated in-memory DuckDB instance, materializes the per-role tables,
  detaches the source database, clears `allowed_directories`/`allowed_paths`, sets
  `enable_external_access = false`, and locks configuration.
- **API validation & logging (`app/api.py`).** `history` entries are validated with Pydantic
  (`role` in `{"user", "assistant"}`, string `content`), and appends to `logs/requests.jsonl` are
  serialized with a thread lock.
- **Numeric grounding (`copilot/graph.py`).** Post-generation `unsupported_numbers()` checks
  numbers in the answer against source numbers (allowing exact, scaled, and percentage spellings
  without collapsing non-zero numbers to zero) and reports untraceable figures in the API response
  and UI.
- **Fiscal years (`scripts/download_data.py`).** Labels follow each retailer's own convention
  (e.g., Walmart and Best Buy years ending in January are labeled with that calendar year; Target,
  Home Depot, and Lowe's use the prior calendar year).

## Setup and run

Full local execution requires Apple-silicon macOS (`mlx` and `mlx-lm`) and downloaded data in
`data/` (which is gitignored).

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# 1. Download 10-Ks, XBRL company facts (SEC requires a real contact email in User-Agent), and UCI retail data
SEC_CONTACT="you@example.com" .venv/bin/python scripts/download_data.py

# 2. Parse/chunk 10-Ks and build the DuckDB warehouse
.venv/bin/python -m copilot.ingest
.venv/bin/python -m copilot.structured

# 3. Start the API and Streamlit UI (in separate terminals)
.venv/bin/uvicorn app.api:app --port 8000
.venv/bin/streamlit run app/ui.py
```

Environment overrides: `LLM_MODEL`, `EMBED_MODEL`, `RERANK_MODEL` (`copilot/config.py`),
`SEC_CONTACT` (`scripts/download_data.py`), and `COPILOT_API` (`app/ui.py`, default
`http://localhost:8000`).

Run the evaluation harness (requires downloaded `data/` and MLX for `sql`/`e2e`; writes JSON files
under `eval/results/`):

```bash
.venv/bin/python -m eval.run_eval retrieval
.venv/bin/python -m eval.run_eval sql
.venv/bin/python -m eval.run_eval e2e

# Re-score saved v2 E2E answers against DuckDB without running MLX
.venv/bin/python -m eval.rescore
```

## Testing

An offline pytest suite in `tests/` runs without `mlx`, model downloads, or `data/` (using small
temporary DuckDB fixtures and stubbed LLM/embedder calls):

```bash
pip install duckdb faiss-cpu fastapi httpx langgraph numpy pandas pydantic pytest rank-bm25 requests
python -m pytest -v
```

It covers SQL validation, DuckDB `enable_external_access = false` lockdown, per-role isolated
DuckDB tables on aggregate/aliased/filtered queries, numeric grounding, `eval/run_eval.py`
scorers and `eval/rescore.py`, metadata extraction/masking/hash-keyed atomic embedding cache
invalidation, and FastAPI input validation plus concurrent request logging. The same suite runs in
GitHub Actions (`.github/workflows/ci.yml`).

## Project layout

```
app/
  api.py                 FastAPI service (/health, /ask) and JSONL request logging
  ui.py                  Streamlit chat frontend
copilot/
  config.py              Paths, model names, chunking/retrieval constants, ticker aliases
  ingest.py              10-K HTML parser and fixed/semantic chunkers
  structured.py          SEC XBRL + UCI Online Retail II DuckDB warehouse builder
  index.py               Metadata extraction, FAISS HNSW + BM25 + RRF + rerank, hash-keyed cache
  sql_agent.py           DuckDB text-to-SQL with retry, token-level validation, per-role isolated tables
  llm.py                 Lazy-imported MLX Qwen2.5-7B-Instruct wrapper
  graph.py               LangGraph workflow and numeric grounding check
eval/
  build_golden.py        Builds eval/golden.jsonl from drafts_doc.jsonl + sql_questions.py
  drafts_doc.jsonl       Drafted 10-K document QA items
  sql_questions.py       Hand-written SQL, hybrid, and unanswerable questions
  golden.jsonl           118-question golden set (68 doc, 25 sql, 15 hybrid, 10 unanswerable)
  judge_calibration.py   8 hand-made faithfulness judge prompt checks
  rescore.py             Re-scores saved v2 E2E answers against DuckDB without running MLX
  run_eval.py            Retrieval, SQL, and end-to-end evaluation harness
  results/               Committed JSON outputs from earlier evaluation runs
scripts/
  download_data.py       Downloads SEC EDGAR filings/XBRL and UCI Online Retail II
tests/
  test_sql_agent.py      SQL validation, DuckDB external-access lockdown, ACL view tests
  test_scoring.py        Numeric grounding and eval scorer regression tests
  test_index_and_api.py  Filter extraction, ACL mask, cache hash, and API validation tests
docs/
  streamlit_ui.png       UI screenshot
```

## End-to-end accuracy (re-scored saved answers)

The headline accuracy table below re-scores the **saved** v2 answers from
`eval/results/e2e_agent_v2.json` and `eval/results/e2e_naive_rag_v2.json` with the current
`numbers_present` scorer against the DuckDB warehouse (`python -m eval.rescore`, writing
`eval/results/e2e_rescored_v2.json`) without re-running the model. The old accuracy column is
retained only for comparison and marked **earlier, too lenient scorer**.

In the earlier scorer, `numbers_present()` returned `True` whenever `gold_sql` returned strings,
which passed wrong company names (such as "Bed Bath & Beyond" on `sql-012`) and non-answers. In
addition, `_variants()` mapped every number under `5e8` to `0`/`0.0`/`0.00`, letting wrong SQL
outputs (`sql-021`–`sql-024`) and year-only naive-RAG refusals match by accident.

Under the current scorer, `sql-022` is rejected because the saved answer names the month without
the year. Saved verdicts are kept unchanged for `doc`, refused, and unanswerable rows; `doc`
answers (and faithfulness) are judged by the same 7B local model (`Qwen2.5-7B-Instruct-4bit`).

| System | Question type | N | Earlier, too lenient scorer | Re-scored | 95% bootstrap CI (B=1,000) |
|---|---|---:|---:|---:|---:|
| Agent (v2) | All answerable | 108 | 96/108 (88.9%) | 90/108 (83.3%) | [75.9%, 89.8%] |
| Agent (v2) | doc | 68 | 58/68 (85.3%) | 58/68 (85.3%) | [76.5%, 92.7%] |
| Agent (v2) | sql | 25 | 25/25 (100.0%) | 20/25 (80.0%) | [64.0%, 92.0%] |
| Agent (v2) | hybrid | 15 | 13/15 (86.7%) | 12/15 (80.0%) | [60.0%, 100.0%] |
| Agent (v2) | unanswerable | 10 | 10/10 (100.0%) | 10/10 (100.0%) | [100.0%, 100.0%] |
| Naive RAG (v2) | All answerable | 108 | 87/108 (80.6%) | 73/108 (67.6%) | [58.3%, 75.9%] |
| Naive RAG (v2) | doc | 68 | 60/68 (88.2%) | 60/68 (88.2%) | [80.9%, 95.6%] |
| Naive RAG (v2) | sql | 25 | 19/25 (76.0%) | 6/25 (24.0%) | [8.0%, 44.0%] |
| Naive RAG (v2) | hybrid | 15 | 8/15 (53.3%) | 7/15 (46.7%) | [20.0%, 73.3%] |
| Naive RAG (v2) | unanswerable | 10 | 0/10 (0.0%) | 0/10 (0.0%) | [0.0%, 0.0%] |

## Earlier results (not reproduced)

The tables below come from earlier committed runs in `eval/results/*.json` against the 118-question
golden set (`eval/golden.jsonl`). Because `data/` is gitignored and MLX runs only on Apple silicon,
none of these runs were repeated after the recent fixes.

### Other saved end-to-end metrics (`eval/results/e2e_agent_v2.json` vs `eval/results/e2e_naive_rag_v2.json`, 118 questions)

These non-accuracy metrics from the saved v2 run were not re-run (see the re-scored accuracy table
above for end-to-end answer accuracy).

| Metric | Naive RAG (v2) | Agent (v2) |
|---|---|---|
| Faithful answers (LLM judge, answered questions) | 53.5% | 84.3% |
| Unanswerable questions refused (10) | 0/10 | 10/10 |
| False refusals on answerable questions | 0% | 3.7% |
| Answers with a number not found in the sources | 2.5% | 0% |
| p50 / p95 latency | 7.3 s / 14.1 s | 7.6 s / 14.8 s |
| Mean tokens per question | 2,769 | 3,052 |

In the earlier v1 run (`eval/results/e2e_agent_v1.json`), trusting the LLM router outright produced
57.6% routing accuracy, 26.9% false refusals, and 44.1% doc accuracy, which motivated making the
router advisory in v2.

### Retrieval (`eval/results/retrieval.json`, 68 doc questions, k=10)

A hit requires a retrieved chunk from the matching company and fiscal year containing the gold
evidence sentence. Full 16-row grid is in `eval/results/retrieval.json`.

| Chunking | Retriever | Filters | Recall@1 | Recall@5 | MRR@10 | p50 latency |
|---|---|---|---|---|---|---|
| fixed | dense | no | 0.529 | 0.809 | 0.644 | 6.5 ms |
| fixed | dense | yes | 0.574 | 0.824 | 0.685 | 6.4 ms |
| fixed | BM25 | yes | 0.721 | 0.926 | 0.817 | 1.2 ms |
| fixed | hybrid + rerank | yes | 0.779 | 0.926 | 0.848 | 129 ms |
| semantic | dense | yes | 0.647 | 0.794 | 0.717 | 7.0 ms |
| semantic | BM25 | yes | 0.824 | 0.941 | 0.883 | 1.7 ms |
| semantic | hybrid (RRF) | yes | 0.735 | 0.882 | 0.804 | 9.4 ms |
| semantic | hybrid + rerank | no | 0.750 | 0.926 | 0.836 | 126 ms |
| semantic | hybrid + rerank | yes | 0.853 | 0.912 | 0.880 | 111 ms |

### Text-to-SQL (`eval/results/sql.json`, 25 SQL questions)

| Execution accuracy | First attempt | Recovered by retry | Valid SQL |
|---|---|---|---|
| 84% (21/25) | 76% | 2 | 100% |

## Known limits

- **Hardware and data prerequisites.** `mlx` and `mlx-lm` require Apple-silicon macOS, and `data/`
  is gitignored so the API, UI, and evaluation harness require live downloads from SEC EDGAR (with a
  valid `SEC_CONTACT` email) and UCI Online Retail II followed by `copilot.ingest` and
  `copilot.structured`.
- **Demo authentication only.** `app/api.py` trusts the `X-User` HTTP header and defaults to
  unrestricted `analyst`; a real deployment must replace this with authenticated identity tokens.
- **Year-filter fallback asymmetry.** In `copilot/index.py`, when a fiscal-year or item filter
  matches no chunks, unrestricted `analyst` queries fall back to company-only chunks (which can
  surface filings from another year), whereas restricted roles do not fall back.
- **Advisory routing vs logged route.** `copilot/graph.py` overrides `sql` → `hybrid` and in-scope
  `none` → `doc`, while `eval/run_eval.py` logs the router model's raw `llm_route` label when
  computing `routing_accuracy`.
- **Evaluation methodology.** The 68 doc questions were LLM-drafted from target 10-K passages (so
  retrieval and lexical BM25 scores are optimistic), v2 routing and prompt changes were guided by
  error analysis on the same 118-question set (no held-out split), and the same 7B local model
  serves as judge for doc correctness and faithfulness (`eval/judge_calibration.py` has 8 hand-made
  checks with no committed result file).

Data sources: SEC EDGAR filings and XBRL company facts (public), and the
[UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) dataset (CC BY 4.0).

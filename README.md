# RAG Chatbot on AWS (free hybrid)

A chatbot that answers questions about a plant's maintenance records, with the
source document of every fact cited, "I don't know" when the records don't
cover a question, guardrails against unsafe input, and a measured retrieval
accuracy. Runs on AWS serverless at about $0/month by using open-source
embeddings and a free-tier LLM.

> All data in this repo is synthetic. The plant, people, machines and events
> are fictional.

## Overview
_To be written as the project progresses._

## Architecture
_Diagram to be added in Phase 8._

Ingestion: S3 upload -> ingest Lambda (chunk, embed with fastembed) -> Postgres + pgvector
Questions: chat page -> API Gateway -> query Lambda (embed, vector search, guardrails) -> LLM -> answer with citations

## Tech stack
| Layer | Choice |
|---|---|
| Compute / API | AWS Lambda (Python 3.12), API Gateway HTTP API |
| Storage / front end | S3, CloudFront |
| Embeddings | fastembed + BAAI/bge-small-en-v1.5 (open source) |
| LLM | Gemini API free tier, OpenRouter free models as fallback (provider adapter) |
| Vector store | PostgreSQL + pgvector (Supabase free tier) |
| Guardrails | Presidio PII masking, similarity threshold, topic and injection checks |
| IaC / CI/CD | Terraform, GitHub Actions with OIDC |

## Dataset
`scripts/generate_logs.py` builds a fictional precured tread rubber plant's
records for 1 Sep - 30 Nov 2026 (deterministic, seed 42):

| Type | Count | Example |
|---|---|---|
| Daily maintenance and utility logs | 91 | `LOG-2026-10-14` |
| Work orders (breakdowns and planned jobs) | 131 | `WO-0071` |
| Equipment manuals (hand-written) | 5 | `MAN-COMP` |

The daily log layout mirrors a real paper maintenance sheet (utility meter
readings, diesel, generator hours, compressors, checklist, works details,
spares, technicians). Three multi-document story arcs (recurring compressor
trips, an extruder gearbox leak, a heater soot problem) test questions that
need more than one document.

```bash
python scripts/generate_logs.py      # regenerate data/sample_docs
python scripts/build_questions.py    # regenerate eval/questions.jsonl
pytest -q                            # all unit tests
```

## Evaluation
`eval/questions.jsonl` has 30 hand-written questions: 25 answerable (single
lookups, multi-document, manuals, date-specific log facts) and 5 the documents
cannot answer. Each answerable question stores an exact evidence quote that the
tests verify against its source documents.

Run against the documents currently loaded in pgvector:

```bash
python eval/run_eval.py retrieval    # hit rate @5, MRR @5 (no LLM calls, free)
python eval/run_eval.py answers      # citation accuracy, refusals (30 LLM calls, cached)
```

Results are saved per chunk size in `eval/results/` and summarised in
[`eval/results.md`](eval/results.md). LLM answers are cached by prompt, so
re-runs cost nothing and a run stopped by the free-tier quota resumes later.

Retrieval is scored at the document level over the 5 chunks the LLM sees.
The report also compares the top similarity score of answerable and
unanswerable questions, which is the data for choosing `MIN_SIMILARITY`.

## Run locally (Phase 2 prototype)
Needs Python 3.12, a Supabase project with the `vector` extension enabled, and
a Gemini API key. Commands are for Windows PowerShell.

```bash
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
copy .env.example .env        # then fill in DATABASE_URL and GEMINI_API_KEY
python scripts/list_models.py # pick a flash model, set GEMINI_MODEL in .env
python scripts/ingest_local.py
python scripts/ask.py "Why did COMP-40 keep tripping in October?" --show-chunks
```

### How a question is answered
1. The question is embedded with the same open-source model used for documents
   (bge-small, 384 dimensions, on the CPU).
2. pgvector returns the 5 chunks with the highest cosine similarity, using an
   HNSW index.
3. If even the best chunk is below `MIN_SIMILARITY`, the bot answers "I don't
   know" without calling the LLM.
4. Otherwise the chunks go to the LLM with instructions to answer only from
   them and cite document IDs.
5. Cited IDs are checked against the retrieved chunks; any citation the model
   invented is flagged.

### Design choices
- **Section-aware chunking** (about 400 tokens, 50 overlap) at `##` headings,
  with a header naming the document, date and machine on every chunk.
- **Idempotent ingest**: a fingerprint of text + chunk settings + model skips
  unchanged documents; changed ones are replaced in one transaction.
- **Provider-agnostic LLM** over plain HTTPS (Gemini or OpenRouter), with
  retry and backoff for free-tier rate limits, and an optional fallback model
  (`GEMINI_FALLBACK_MODEL`) used when the primary is overloaded or times out.

## How to deploy
_To be written in Phase 4 and 7._

## Costs
_Measured cost to be added._

## What I learned
_To be written._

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
pytest -q                            # dataset and question checks
```

## Evaluation
`eval/questions.jsonl` has 30 hand-written questions: 25 answerable (single
lookups, multi-document, manuals, date-specific log facts) and 5 the documents
cannot answer. Each answerable question stores an exact evidence quote that the
tests verify against its source documents.

_Results (hit rate @5, MRR, citation accuracy, refusal rate) to be added in Phase 3._

## How to deploy
_To be written in Phase 4 and 7._

## Costs
_Measured cost to be added._

## What I learned
_To be written._

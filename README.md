# LangChain Business RAG — CUAD Edition

Retrieval-Augmented Generation over **510 commercial contracts** from the
[Contract Understanding Atticus Dataset (CUAD)](https://huggingface.co/datasets/theatticusproject/cuad-qa),
driven by **Mistral**, stored in **Supabase**, and evaluated with **RAGAS ≥ 0.2**.

---

## What changed from the original

| Dimension | Original | This fork |
|---|---|---|
| LLM | DeepSeek | **Mistral** (`mistral-large-latest`) |
| Conversation memory | `InMemoryCache` | **Supabase** `conversation_history` table |
| Python | 3.8 | **3.11+** |
| RAGAS | 0.1.21 (pinned) | **≥ 0.2** (current API) |
| Dataset | Sample business docs | **CUAD** — 510 contracts, 13,101 annotations, 41 clause types |
| Evaluation | Hand-crafted questions | **Real CUAD expert annotations** as ground truth |

---

## Dataset — CUAD

- **510 commercial contracts** from SEC EDGAR (25 contract types)
- **13,101 expert-annotated clause spans** across **41 label categories**
- Label examples: Governing Law · Termination For Convenience · Limitation of Liability ·
  Non-Compete · Liquidated Damages · IP Ownership Assignment · …
- License: **CC BY 4.0** (free for commercial use)
- HuggingFace: `theatticusproject/cuad-qa`

---

## Architecture

```
CUAD (HuggingFace)
        │
        ▼
  cuad_loader.py          deduplicate → 1 Document per contract
        │
        ▼
   splitter.py            RecursiveCharacterTextSplitter (chunk_size=320)
        │
        ├──► Chroma        dense retrieval (sentence-transformers embeddings)
        └──► BM25Okapi     sparse retrieval
                │
                ▼
        CrossEncoder        reranking (BAAI/bge-reranker-base)
                │
                ▼
        ChatMistralAI       grounded answer generation (JSON output)
                │
        Supabase memory     per-session conversation history (persisted)
```

---

## Quick start

### 1. Install

```bash
python -m venv .venv && source .venv/bin/activate   # Python ≥ 3.11
pip install -r requirements.txt
```

> If you have other packages like `chainlit`, `gradio`, or `unstructured-client` installed in the same environment, use a fresh virtual environment before installing this project.

### 2. Configure

```bash
cp .env.example .env
# Edit .env — at minimum set MISTRAL_API_KEY
```

### 3. Set up Supabase (optional)

Open the [Supabase SQL editor](https://app.supabase.com) and run `supabase_setup.sql`.
Then fill in `SUPABASE_URL` and `SUPABASE_SERVICE_KEY` in `.env`.

If you leave those blank the app falls back to in-process dict memory (fine for local dev).

### 4. Run

```bash
# Fast local dev — loads 50 contracts (~30 s startup)
MAX_CONTRACTS=50 python main.py

# Full dataset — loads all 510 contracts (~5 min startup on first run)
python main.py
```

Swagger UI: http://localhost:8000/docs

---

## API reference

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/chat` | Ask a question over the contracts |
| `POST` | `/api/v1/session/{id}/reset` | Clear a session's history |
| `GET` | `/api/v1/sessions` | List active sessions |
| `POST` | `/api/v1/ingest/path` | Add extra documents at runtime |
| `GET` | `/api/v1/cache` | LLM cache stats |
| `POST` | `/api/v1/cache/reset` | Clear the LLM cache |
| `POST` | `/api/v1/evaluate` | Run RAGAS over CUAD annotations |
| `GET` | `/api/v1/cuad/stats` | Dataset summary (clause distribution) |
| `GET` | `/api/v1/health` | Health check |

### Chat example

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "user-1", "question": "Which contracts contain uncapped liability clauses?"}'
```

### Evaluate example

```bash
# Evaluate 20 random Q&A pairs from CUAD
curl -X POST http://localhost:8000/api/v1/evaluate \
  -H "Content-Type: application/json" \
  -d '{"n_samples": 20}'

# Evaluate only Governing Law and Termination clauses
curl -X POST http://localhost:8000/api/v1/evaluate \
  -H "Content-Type: application/json" \
  -d '{"n_samples": 15, "clause_types": ["Governing Law", "Termination For Convenience"]}'
```

### CUAD stats example

```bash
curl http://localhost:8000/api/v1/cuad/stats
# → {"total_qa_pairs": 7412, "unique_contracts": 423, "unique_clause_types": 41,
#    "top_clause_types": [["Governing Law", 498], ["Termination For Convenience", 489], ...]}
```

---

## RAGAS metrics (≥ 0.2)

| Metric | What it measures |
|---|---|
| `faithfulness` | Answer is grounded in retrieved chunks (no hallucination) |
| `answer_relevancy` | Answer directly addresses the question |
| `context_recall` | Retrieved chunks cover the ground-truth answer span |
| `context_precision` | Retrieved chunks are tightly relevant (no noise) |
| `answer_correctness` | Answer matches the expert-annotated CUAD answer span |

---

## Project layout

```
.
├── app/
│   ├── api.py              FastAPI routes
│   ├── cache.py            ObservableInMemoryCache (LLM response cache)
│   ├── config.py           Pydantic settings (reads .env)
│   ├── cuad_loader.py      CUAD → LangChain Documents + Q&A pairs
│   ├── document_loader.py  Multi-format loader (PDF, DOCX, TXT, MD)
│   ├── embeddings.py       sentence-transformers embeddings
│   ├── evaluation.py       RAGAS evaluation driven by CUAD annotations
│   ├── knowledge_base.py   Hybrid BM25 + dense retrieval + reranking
│   ├── models.py           Pydantic I/O schemas
│   ├── prompts.py          Query rewrite + answer prompts
│   ├── rag_chain.py        RAGService (Mistral, full pipeline)
│   ├── session_manager.py  Supabase conversation memory
│   ├── splitter.py         RecursiveCharacterTextSplitter
│   ├── startup.py          AppState singleton (built at process start)
│   └── vector_store.py     Chroma vector store helpers
├── main.py                 FastAPI app + uvicorn entry point
├── supabase_setup.sql      One-time table creation for Supabase
├── requirements.txt
└── .env.example
```

---

## CUAD clause types (all 41)

Affiliate License-Licensee · Affiliate License-Licensor · Agent Duration ·
Anti-Assignment · Audit Rights · Cap On Liability · Change Of Control ·
Competitive Restriction Exception · Covenant Not To Sue · Document Name ·
Effective Date · Exclusivity · Expiration Date · Governing Law ·
IP Ownership Assignment · Insurance · Irrevocable Or Perpetual License ·
Joint IP Ownership · License Grant · Liquidated Damages ·
Minimum Commitment · Most Favored Nation · No-Solicit Of Customers ·
No-Solicit Of Employees · Non-Competition · Non-Disparagement ·
Non-Transferable License · Notice Period To Terminate Renewal ·
Parties · Post-Termination Services · Price Restrictions ·
Renewal Term · Revenue/Profit Sharing · Rofr/Rofo/Rofn ·
Source Code Escrow · Termination For Convenience · Third Party Beneficiary ·
Uncapped Liability · Unlimited/All-You-Can-Eat License · Volume Restriction ·
Warranty Duration

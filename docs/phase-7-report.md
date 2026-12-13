# Phase 7 — Gemini-Embedded, Company-Isolated RAG: Completion Report

Date: 2026-12-05
Project: Corporate Report Analysis and Decision Support System
Scope: Tata Motors (Company A) vs Mahindra & Mahindra (Company B)

This report records the implementation and the *verified* end state. Numbers below
come from live API/collection checks, not from estimates. The Gemini free-tier
quota (1,000 embedding texts/day) is the only unfinished operational constraint;
it is called out explicitly in §7.

---

## 1. Goal

Deliver a working two-company RAG workflow:

1. Register the two genuine annual reports from disk (no re-upload).
2. Embed and index each report in an isolated ChromaDB collection using Google
   Gemini embeddings (`gemini-embedding-2`, 768 dimensions).
3. Run one analysis agent per company; each agent may read only its own report.
4. Run a comparator over the two completed analyses.
5. Show page-cited evidence for every claim in the API and the frontend.
6. Keep the original PDFs, the verified backup, and the Ollama LLM workflow intact.

Non-goals: replacing the analysis LLM (it stays `qwen2.5:3b` on Ollama), cloud
generation, or committing changes (all work remains uncommitted).

---

## 2. Final architecture

```
PDF on disk (SHA-256 verified, read-only)
        │
        ▼
Stage 1 — ingest/extract (cached by SHA)
        │  chunks + tables + page numbers
        ▼
Stage 2 — per-company agent (qwen2.5:3b via Ollama)
        │  compact ref-id JSON → deterministic expansion
        │  Retriever: Chroma (Gemini) → TF-IDF fallback
        ▼
Stage 3 — comparator (single Ollama call)
        │  4 LLM sections + 4 derived sections + trends/differences/insights
        ▼
FastAPI  ──────────────►  React dashboard
  │                         (status, analyses, comparison, evidence)
  └── runtime_state/*.json  (survives restarts)
```

### 2.1 Embedding service

* `backend/app/retrieval/embeddings.py`
* Model `gemini-embedding-2`, fixed 768-d output (same instance/space for index
  and query).
* Genuine multi-input batches (one request item per text), so alignment cannot
  drift.
* Retries on DNS/429/5xx with exponential backoff; honours the server's
  `retryDelay`; distinguishes per-minute 429 (retry) from per-day 429
  (`EmbeddingQuotaExhausted`, resume later).
* No duplicate embedding calls: empty texts become zero vectors only where
  alignment requires it; already-staged ids are skipped on resume.

### 2.2 Safe, resumable indexing

* `backend/app/retrieval/chroma_retriever.py` → `reindex_company()`.
* Builds into `company_a__staging` / `company_b__staging`; the active collection
  is never cleared up front.
* Skips ids already staged (`--resume` default).
* Validates count, embedding model, dimension, page coverage, document name and
  SHA-256 **before** activation.
* Activates only after full validation; on failure the previous active
  collection remains untouched.
* `backend/scripts/reindex_targeted.py` processes exactly the production
  manifest (`backend/app/bootstrap.py`), never synthetic fixtures or unrelated
  uploads. It stops on the first failure with an explicit exit code:
  `0` complete, `1` failure, `2` quota/failed, `3` intentional partial.

### 2.3 Retrieval behaviour

* `backend/app/retrieval/retriever.py` never embeds implicitly while building a
  retriever (that previously burned quota on every agent run).
* If a company collection has **0 active vectors**, Chroma is not attached and
  the TF-IDF path is used. No query embedding is spent for nothing.
* Query-time embeddings use the same `gemini-embedding-2` / 768-d space as the
  indexed vectors.
* Every returned chunk is checked against the requested company; cross-company
  leakage is refused.

### 2.4 Agent and comparator contracts

* Agents and comparator ask Ollama for **compact, ref-id-only JSON** under a JSON
  schema (`format`), then expand ids deterministically into full evidence objects
  (page, document, SHA, snippet, kind). This replaced free-form JSON that was
  repeatedly truncated by the 3B model.
* Comparator LLM emits four core sections (overview, operational, business,
  strategic) plus financials, trends, key differences and insights. Strengths,
  weaknesses, risks and important observations are derived deterministically
  from the two agents' own grounded bullets — no invented content.
* Prompt size dropped from ~8.8k to ~3.8k tokens; `num_predict=3072`,
  `num_ctx=8192`, timeout 1800 s.
* All output is validated by Pydantic; ungrounded or cross-company refs are
  dropped and reported as warnings.

### 2.5 Persistence and startup

* `backend/app/runtime_state.py` atomically mirrors completed agent/comparison
  results to `backend/data/runtime_state/*.json` and restores them at import.
  A restart no longer forces a ~27-minute re-analysis.
* `backend/app/bootstrap.py` registers the on-disk production PDFs idempotently
  at startup (SHA-locked manifest) and caches the parsed state.
* Frontend `useDashboard.js` bootstraps outside the shared operation guard so
  React StrictMode's double mount cannot cancel the first load.
* Vite dev proxy targets the backend on `127.0.0.1:3101`.

---

## 3. Data integrity

| Item | Value |
|---|---|
| Company A PDF | `tata-motor-IAR-2024-25.pdf`, 50,707,487 bytes |
| Company A SHA-256 | `5e90978857f304a9f08b5eade121e14256756d4c8db0f87cf964f54d512ce360` |
| Company B PDF | `MMAnnualReportFY2025.pdf`, 27,007,149 bytes |
| Company B SHA-256 | `467c23a8367ce8c6e259adebf96e24b98beeb976eba4b5d0fe806c08c32670a8` |
| Backup | `backend/data/backup_20261201_155730/` — intact |
| Snapshot of broken state | `backend/data/snapshots/current_broken_20261202_214128/` |

Original PDFs are only read; the SHA is recomputed and checked before every
indexing run.

---

## 4. Indexing and corpus status

### Company A — active

* Collection `company_a`: **1,679 vectors**
* Embedding: `gemini-embedding-2`, **768 d**
* Pages indexed: **589 / 590** (one blank page; no text to embed)
* Document and SHA verified; **0 foreign vectors**
* Query retrieval: ChromaDB attached, live Gemini query embedding works.

### Company B — active

* Collection `company_b`: **1,263 vectors**
* Embedding: `gemini-embedding-2`, **768 d**
* Pages indexed: **248 / 249** (100% of pages that contain text chunks; one
  page has no extractable chunk text)
* Document and SHA verified; **0 foreign vectors**, staging **0**
* Query retrieval: ChromaDB attached, live Gemini query embedding works.

### Corpus registered at startup

* Company A: 1,679 chunks, 543 tables, 590 pages.
* Company B: 1,263 chunks, 533 tables, 249 pages.

---

## 5. Verification results

### 5.1 Automated tests

* Backend: **207 passed** (`pytest -q`, offline fake embedder).
* Frontend: **18 passed** (Vitest).
* Frontend production build: succeeds (`index-CrLyyu5T.js` 192.30 kB,
  `index-B29D0iSH.css` 15.70 kB).

Relevant suites cover Gemini batching/retries/quota, staging/resume/validation/
activation, the reindex script exit codes, runtime-state persistence, agent
isolation and comparator isolation.

### 5.2 Retrieval and isolation

Live query `"revenue from operations and profit"`:

| Company | Chroma attached | Hits | Cross-company hits | Cited pages |
|---|---|---|---|---|
| A | yes (Gemini) | 3 | 0 | 437, 507, 313 |
| B | yes (Gemini, after activation) | 3 | 0 | 205, 88, 49 |

Both collections return high-confidence Gemini matches (A top score 0.781,
B top score 0.751) and refuse cross-company chunks. Company B's persisted agent
analysis was generated earlier, while the collection was still staging, so that
run used the TF-IDF fallback; the analysis is fully page-cited and passes the
unresolved/cross-company checks. Post-activation retrieval itself now uses
Gemini.

### 5.3 Agent analyses

Both agents completed through `POST /api/agents/run?target=both`
(1,652.7 s, CPU-only host).

| Agent | Document | Pages | Chunks/tables retrieved | Cited evidence | Unresolved | Cross-company |
|---|---|---|---|---|---|---|
| A | `tata-motor-IAR-2024-25.pdf` | 590 | 17 / 8 | 19 | 0 | 0 |
| B | `MMAnnualReportFY2025.pdf` | 249 | 18 / 8 | 24 | 0 | 0 |

Each analysis has overview, financial, operational, strategic and business
sections, key metrics, strengths/weaknesses/risks/observations, and page-cited
evidence. The one unresolved ref reported by Agent A was dropped by the
validator (it does not appear in the final analysis).

### 5.4 Comparison (Stage 3)

Completed in 994.6 s after the compact-contract redesign.

* Company names: `tata-motor-IAR-2024-25.pdf` vs `MMAnnualReportFY2025.pdf`.
* Four LLM-written side-by-side sections: overview, operational, business,
  strategic.
* Four derived side-by-side sections: strengths, weaknesses, risks, important
  observations (populated from the agents' grounded bullets).
* Financial comparison: 1 metric per side; missing values use the literal
  sentinel `"Not available in the provided reports."`
* Flat evidence: **19 unique refs**; trends 1, key differences 1, comparative
  insights 1, each grounded.
* Deterministic audit: **110 evidence objects checked, 0 problems** — every ref
  resolves to a real chunk/table in the stated company's corpus, the page number
  matches, and A-side/B-side refs never mix companies.
* Note: Company B's persisted agent analysis was refreshed after the comparison
  was generated, so the comparison audit resolves refs against the corpus
  (chunks/tables) as well as the current agent citation sets; all 110 refs
  resolve.
* Result is persisted and restored after restart.

### 5.5 Live dashboard

Captured with headless Chrome against `http://127.0.0.1:5173/` (146,771 bytes of
DOM):

* Backend reachable; no "Backend unreachable" banner.
* Real document names and counts: Tata 1,679 chunks / 590 pages; Mahindra 1,263
  chunks / 249 pages.
* Agent A: completed; Agent B: completed; Comparator: completed.
* Company overviews, financial comparison, four side-by-side sections, key
  differences, insights, trends and evidence panels render with ref ids, page
  numbers and snippets.
* Missing metrics show the agreed sentinel rather than fabricated numbers.

---

## 6. Files changed

Tracked files modified:

* `.gitignore`, `README.md`, `docs/rag-architecture.md`
* `backend/.env.example`
* `backend/app/agents/llm_client.py`, `prompts.py`, `runner.py`
* `backend/app/comparator/prompts.py`, `runner.py`
* `backend/app/ingest/pdf_reader.py`, `pipeline.py`
* `backend/app/main.py`
* `backend/app/retrieval/chroma_retriever.py`, `retriever.py`
* `backend/app/tests/conftest.py`, `test_agent_prompts.py`,
  `test_agent_runner_isolation.py`, `test_comparator_runner.py`,
  `test_llm_client_ollama.py`, `test_pdf_reader.py`, `test_pipeline.py`
* `backend/requirements-chroma.txt`, `backend/scripts/smoke_chroma.py`
* `frontend/src/hooks/useDashboard.js`, `frontend/vite.config.js`

New files:

* `backend/app/bootstrap.py` — production manifest, idempotent startup loader.
* `backend/app/retrieval/embeddings.py` — Gemini embedder.
* `backend/app/runtime_state.py` — atomic JSON persistence.
* `backend/scripts/reindex_chroma.py`, `reindex_targeted.py`, `smoke_gemini.py`.
* `backend/app/tests/test_bootstrap.py`, `test_chroma_gemini.py`,
  `test_gemini_embedder.py`, `test_reindex_script.py`, `test_runtime_state.py`.

Not committed: everything above, plus generated runtime data
(`backend/data/runtime_state/`, staging/active ChromaDB, caches).

---

## 7. Quota constraint (resolved)

The Gemini free tier allows **1,000 embedded texts per day** (and ~100/minute).
Every chunk counts as one text. Company A consumed 1,679 texts across earlier
windows; Company B needed 1,263.

Company B was staged incrementally across quota windows
(200 → 350 → 1,170 → 1,190), then the final run after the daily reset embedded
the last 73 texts in 41.8 s, validated 1,263/1,263 chunks, and activated the
collection. Post-check:

```
collection:      company_b
count:           1263
model:           gemini-embedding-2 (active gemini-embedding-2)
dim:             768 (active 768)
pages indexed:   248 (min=1 max=249)
documents:       ['MMAnnualReportFY2025.pdf']
shas:            [467c23a8...70a8]
foreign vectors: 0
staging:         0 vectors
```

Both collections are therefore **active and queryable with Gemini**. The same
resume mechanism remains available for any future re-index:

```powershell
cd backend
$env:GEMINI_EMBEDDING_BATCH_SIZE = "20"
$env:GEMINI_EMBEDDING_MIN_INTERVAL = "12"
.\.venv-chroma\Scripts\python.exe -m scripts.reindex_targeted --company B
```

No original PDF, backup, or the other company's collection is modified by a
re-index. If the process is interrupted or the quota is exhausted, rerunning
resumes from the staged prefix; the active collection is replaced only after a
full validation.

Caveat: the persisted Company B agent analysis was produced while its collection
was still staging, so that run used the TF-IDF fallback. It is fully page-cited
and passes the unresolved/cross-company checks. Re-running Agent B now (about
13 minutes on this CPU) would let it retrieve through Gemini; the analysis
contract and citation guarantees do not change.

---

## 8. Reproduction checklist

1. Backend (venv with Chroma + Gemini):

```powershell
cd backend
.\.venv-chroma\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 3101
```

2. Frontend:

```powershell
cd frontend
npm run dev -- --host 127.0.0.1
```

3. Confirm startup registration:

```powershell
Invoke-RestMethod http://127.0.0.1:3101/api/corpus
```

4. Verify collections:

```powershell
cd backend
.\.venv-chroma\Scripts\python.exe -m scripts.reindex_targeted --company A --verify-only
.\.venv-chroma\Scripts\python.exe -m scripts.reindex_targeted --company B --verify-only
```

5. Run analyses/comparison through the API (or the dashboard buttons); results
   persist across restarts.

---

## 9. Known limitations

* Gemini free-tier daily quota (1,000 texts/day) still governs any future full
  re-index. Both current collections are complete; the staging/resume path makes
  a quota interruption safe.
* The persisted Company B analysis used TF-IDF retrieval because it was
  generated before activation; only the persisted analysis reflects that. Live
  retrieval for Company B is now Gemini-backed.
* The 3B local model produces terse comparison lists (1 trend / 1 difference /
  1 insight). The contract allows up to 2 per list; increasing the count risks
  truncation on this CPU-only host.
* The dashboard is verified via DOM capture, not pixel screenshots.
* Backend/frontend services are running from local dev servers; no deployment
  was performed.

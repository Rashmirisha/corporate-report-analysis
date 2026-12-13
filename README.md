# Corporate Report Analysis and Decision Support System

An AI-powered system for analyzing corporate annual reports, extracting business and financial insights, and comparing two companies using Retrieval-Augmented Generation (RAG), semantic analysis, and dual-agent architecture.

## 1. Project Overview

Corporate annual reports contain large amounts of financial, operational, and strategic information. Manually reviewing multiple reports and identifying meaningful differences can be time-consuming.

The **Corporate Report Analysis and Decision Support System** automates this process by allowing users to upload annual reports, retrieve relevant information, generate structured company analyses, and compare two organizations using evidence-grounded AI.

The system emphasizes:
- Accurate information extraction from annual reports.
- Source-grounded responses with document and page references.
- Independent analysis of two companies.
- Evidence-based company comparison.
- Prevention of cross-company information leakage.
- Reliable persistence of uploaded documents and analysis results.

## 2. Key Features

### PDF Upload and Processing
- Upload any text-based corporate annual report into either comparison slot.
- Infer a company display name from PDF cover text/metadata, falling back to the filename.
- Restore the active PDF and parsed corpus after backend restart.
- Replace or remove a report without mixing vectors or analysis with another upload.
- Validate PDF readability before storing files.
- Reject invalid or corrupt PDF uploads.
- Extract document text and tables.
- Divide extracted content into searchable chunks.
- Preserve document and page-level metadata.

### Retrieval-Augmented Generation (RAG)
- Generate document embeddings using Google's Gemini embedding model.
- Store and retrieve vectors using ChromaDB.
- Retrieve relevant document chunks for analytical questions.
- Maintain company-specific document collections.
- Associate retrieved evidence with source documents and page numbers.

### Dual-Agent Company Analysis

The system uses two independent analysis agents:

- **Company A Agent:** Analyzes the first company's annual report.
- **Company B Agent:** Analyzes the second company's annual report.

Each agent independently processes its company's retrieved evidence and generates structured analytical results.

### Comparative Analysis

A comparison component analyzes the outputs of both agents.

It supports:
- Company strengths and weaknesses.
- Business and operational insights.
- Risks and opportunities.
- Financial metric comparison when definitions are equivalent.
- Evidence-backed comparative conclusions.

The comparator uses validation and semantic checks to avoid misleading comparisons between unlike financial metrics.

### Data Persistence
- Persist uploaded document metadata.
- Restore company analysis results after backend restart.
- Restore saved comparison results.
- Handle replacement uploads and stale analysis state.
- Maintain independent company state.

## 3. System Architecture

```text
                  USER
                    |
                    v
             FRONTEND (Vite)
                    |
                    v
              FASTAPI BACKEND
                    |
                    v
             PDF UPLOAD MODULE
                    |
                    v
             PDF VALIDATION
                    |
                    v
           TEXT AND TABLE EXTRACTION
                    |
                    v
              TEXT CHUNKING
                    |
                    v
            GEMINI EMBEDDINGS
                    |
                    v
                CHROMADB
               /         \
              /           \
       COMPANY A        COMPANY B
       COLLECTION       COLLECTION
           |                 |
           v                 v
       AGENT A             AGENT B
           |                 |
           v                 v
      STRUCTURED          STRUCTURED
       ANALYSIS            ANALYSIS
           \                 /
            \               /
             v             v
             COMPARATOR
                  |
                  v
          VALIDATION LAYER
                  |
                  v
         COMPARATIVE RESULTS
                  |
                  v
              DASHBOARD
```

## 4. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| Frontend | React |
| Frontend Build Tool | Vite |
| Vector Database | ChromaDB |
| Embedding Model | Gemini Embedding 2 |
| LLM Processing | Locally hosted LLM through llama-server |
| Document Processing | PDF extraction and table processing |
| Testing | Pytest |
| Version Control | Git and GitHub |

## 5. Vector Database Organization

The system maintains separate ChromaDB collections for the two companies.

| Collection | Purpose |
|---|---|
| company_a | Stores Company A document embeddings |
| company_b | Stores Company B document embeddings |

This separation helps prevent retrieval results from one company from contaminating the analysis of another.

### Verified Production Corpus

The Phase 9 integrity check confirmed:

| Collection | Vector count |
|---|---:|
| company_a | 1,679 |
| company_b | 1,263 |
| Total | 2,942 |

ChromaDB integrity check: **OK**.

## 6. Project Structure

The following represents the main application structure.

```text
corp-report-analysis/
│
├── backend/
│   ├── app/
│   │   ├── agents/
│   │   ├── comparator/
│   │   ├── financial/
│   │   ├── ingest/
│   │   ├── retrieval/
│   │   ├── schemas.py
│   │   ├── bootstrap.py
│   │   └── main.py
│   │
│   ├── tests/
│   ├── data/
│   ├── .env.example
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   └── components/
│   ├── package.json
│   └── vite.config.js
│
├── docs/
│   └── phase-9-test-report.md
│
└── README.md
```

## 7. Installation and Setup

### Prerequisites

- Python 3.10 or a compatible version supported by the project dependencies.
- Node.js and npm.
- Google Gemini API key.
- Git.
- Sufficient system memory and storage for PDF processing and local LLM execution.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Rashmirisha/corporate-report-analysis.git

cd corporate-report-analysis
```

### Step 2: Backend Setup

```bash
cd backend

python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt -r requirements-chroma.txt
```

### Step 3: Environment Configuration

Create a `.env` file using `.env.example`.

Configure the required credentials and settings, including:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Configure additional embedding, database, and LLM settings according to `.env.example`.

**Important:** Never commit `.env` files, API keys, or other credentials to GitHub.

### Step 4: Start the Backend

```bash
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 3101
```

### Step 5: Frontend Setup

Open another terminal:

```bash
cd frontend

npm install

npm run dev
```

Use the local development URL printed by Vite.

Ensure that the frontend API proxy and backend port are configured consistently.

### Step 6: Local LLM Configuration

The comparison workflow uses a locally hosted LLM through `llama-server`.

Configure the model and server settings according to the project's environment configuration.

The Phase 9 comparator was validated using:
- 16K context window.
- 4K output limit.
- Raw response capture.
- Resilient JSON extraction and repair.

## 8. API Endpoints

The application exposes the following primary API operations.

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | GET | Check backend health |
| `/api/ingest/upload` | POST | Upload and ingest annual reports |
| `/api/corpus` | GET | Retrieve corpus information |
| `/api/agents/run` | POST | Execute company analysis agents |
| `/api/comparison/run` | POST | Generate company comparison |

Additional status and persistence endpoints may be available depending on the application configuration.

## 9. Financial Comparison and Validation

Financial comparison requires more than matching numerical values.

For example, comparing online-store sales from one company with total company revenue from another would produce a misleading conclusion.

The system therefore includes:
- Financial metric extraction and normalization.
- Metric-definition validation.
- Evidence reference validation.
- Semantic comparison checks.
- Rejection or withholding of unsupported comparisons.

When equivalent financial metrics cannot be verified for both companies, the comparator explicitly withholds the numerical comparison rather than inventing a result.

## 10. Testing and Validation

The backend test suite covers ingestion, retrieval, agents, comparison, JSON extraction, persistence, and related functionality.

### Current Local Verification (2026-12-12)

| Test | Result |
|---|---|
| Backend test suite | 221 passed |
| Failed backend tests | 0 |
| Frontend test suite | 22 passed |
| Frontend production build | Passed (Vite; one large-chunk advisory) |
| Two-company upload, Chroma isolation, dual-agent/comparator flow | Passed with generated PDFs, fake embeddings and stub LLMs |
| Replacement, deletion metadata, and corpus restart restoration | Passed in regression tests |
| Dependency consistency (`pip check`) | Passed |

The full backend suite and the frontend suite were run in this checkout. The
new-company flow uses generated Juniper Labs and Orchid Robotics PDFs, a local
Chroma store with deterministic fake embeddings, and stub LLM responses. It
checks source/page metadata and company isolation, then replaces one report and
simulates restoring the corpus after a restart. No live Gemini or Ollama
requests were made during this verification.

The historical comparator validation below is retained as a prior report, not
as a test run repeated during the current local verification.

### Historical Comparator Validation

The fixed comparator was tested using saved Amazon and Walmart analyses.

| Validation | Result |
|---|---|
| Company identity | Correct |
| Evidence references | 188 |
| Unresolved references | 0 |
| Ungrounded references | 0 |
| Incorrect page references | 0 |
| SHA/document mismatches | 0 |
| Unlike financial metric comparisons | None |

The comparator correctly withheld unsupported financial comparisons.

### Production Data Integrity

The Phase 9 verification also confirmed:
- Production PDF files remained unchanged.
- Production ChromaDB was inspected read-only.
- Both company collections retained their expected vector counts.
- No API keys were exposed.
- Phase 9 testing used isolated data directories.

## 11. Current Limitations

The following limitations were identified during Phase 9:

1. The analysis agents did not consistently extract all headline financial totals.
2. Some financial comparisons therefore lack sufficient equivalent evidence.
3. Section-level hints and claim-level summaries require improvement.
4. SWOT outputs can be made more comprehensive.
5. Some extracted tables remain single-column.
6. Frontend browser-based end-to-end testing remains separate from the completed JSX syntax check.

These are identified improvement areas rather than claims of completed functionality.

## 12. Future Enhancements

Potential improvements include:

- Improve financial headline metric extraction.
- Introduce stronger claim-level evidence verification.
- Improve table reconstruction and multi-column table extraction.
- Enhance SWOT analysis and risk identification.
- Add comprehensive frontend end-to-end tests.
- Improve comparison visualizations and financial dashboards.
- Support additional companies and larger document collections.
- Improve processing efficiency for large annual reports.

## 13. Research and Development

This project explores the application of Retrieval-Augmented Generation, multi-agent systems, semantic validation, and vector databases to corporate financial report analysis.

The architecture focuses on making AI-generated insights more traceable, reproducible, and reliable through document-level evidence and independent company analysis.

## 14. Project Status

**Current checkout: dynamic two-slot report workflow implemented and locally verified.**

- Backend: 221 tests passed.
- Frontend: 22 tests passed; production build passed.
- Upload, replacement, deletion metadata, restart restore, Chroma isolation, and automatic dual-agent comparison: covered by offline regression tests.
- Live Gemini and Ollama integration: not exercised in this verification.

The system supports two active comparison slots (A and B); it is not an
unbounded multi-company workspace. Company identity detection is best-effort,
and scanned PDFs requiring OCR are not supported.

## 15. License

This project is licensed under the **MIT License**.

Copyright (c) 2026 Rashmi Risha J

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY.

See the [MIT License](LICENSE) file for the complete license terms.

---

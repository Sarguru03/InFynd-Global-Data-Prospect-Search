# InFynd Global MCP Server

An AI-powered **FastAPI** microservice that acts as the backend orchestrator for the InFynd Global Business Database. It receives natural-language user queries, decomposes them into structured filter operations via an LLM-driven orchestrator, and returns enriched, categorised business data filters along with conversational responses.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Project Structure](#project-structure)
- [API Endpoints](#api-endpoints)
- [Environment Variables](#environment-variables)
- [Setup & Execution](#setup--execution)
- [Key Components](#key-components)

---

## Architecture Overview

```
User Query
    │
    ▼
┌──────────────┐
│  FastAPI API │  (api.py)
└──────┬───────┘
       │
       ▼
┌──────────────────┐     ┌───────────────┐
│   Orchestrator   │───▶│   LLM Client   │  (OpenAI-compatible API + Langfuse tracing)
│  (JSON Planner)  │     └───────────────┘
└──────┬───────────┘
       │  generates execution plan
       ▼
┌──────────────────────────────────────────────────┐
│               Tool Execution Layer               │
│  ┌────────────┐ ┌──────────┐ ┌────────────────┐  │
│  │ Subsector  │ │ Job Title│ │ Location / Size│  │
│  │ Classifier │ │ Matcher  │ │ / Funding etc. │  │
│  └────────────┘ └──────────┘ └────────────────┘  │
└──────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────┐     ┌───────────┐
│  Redis (Cache)   │     │  MongoDB   │  (Session persistence)
└──────────────────┘     └───────────┘
```

---

## Project Structure

```
mcp_server_global/
├── api.py                          # FastAPI application & endpoint definitions
├── requirements.txt                # Python dependencies
├── .gitignore
├── mtls/                           # mTLS certificates for secure LLM communication
│   └── llm/
│       ├── ca.crt
│       ├── client.crt
│       └── client.key
└── src/
    ├── __init__.py
    ├── agent/
    │   └── orchestrator.py         # LLM-based JSON planner & tool executor
    ├── global_data/
    │   ├── AI_Jobtitle/
    │   │   ├── faiss_jobtitle_matcher.py   # FAISS-based job title matching
    │   │   ├── config/                     # Job title reference data
    │   │   └── prompts/                    # Job title classification prompts
    │   ├── AI_Subsector/
    │   │   ├── SIC_ai_subsector.py         # LLM-based subsector classification
    │   │   ├── ai_subsector_service.py     # Service wrapper
    │   │   ├── config/                     # Sector/industry reference data
    │   │   └── prompts/                    # Subsector classification prompts
    │   └── prompts/                        # Shared global data prompts
    ├── tools/                      # Individual extraction tools
    │   ├── chat.py                 # Conversation response generator
    │   ├── combine.py              # Result aggregator
    │   ├── company_info.py         # Company name, type, website extraction
    │   ├── company_size_rev.py     # Employee size & revenue extraction
    │   ├── contact.py              # Contact info extraction
    │   ├── funding.py              # Funding details extraction
    │   ├── job_title.py            # Job title matching wrapper
    │   ├── location.py             # Location (city, country, postcode) extraction
    │   ├── marketing_touchpoint.py # Marketable channel extraction
    │   ├── signals.py              # Intent & hiring signals extraction
    │   └── subsector.py            # Subsector classification wrapper
    ├── prompts/                    # Jinja2 prompt templates for LLM tools
    │   ├── company_info.jinja2
    │   ├── company_size_rev.jinja2
    │   ├── contact.jinja2
    │   ├── conversation.jinja2
    │   ├── funding.jinja2
    │   ├── location.jinja2
    │   ├── marketing_touchpoint.jinja2
    │   └── signals.jinja2
    ├── utils/
    │   ├── llm.py                  # Async OpenAI client with mTLS & Langfuse
    │   ├── mongo_handler.py        # MongoDB session CRUD & filter merging
    │   ├── redis_handler.py        # Redis caching with deterministic key generation
    │   └── audio.py                # Speech-to-text transcription utility
    └── logs/                       # Runtime log output directory
```

---

## API Endpoints

The server exposes the following endpoints (default base path: `/global`):

### 1. `POST /global/global_chat`

Main conversational endpoint. Accepts a natural-language query, runs the orchestrator to extract structured filters, and returns both a conversational response and the accumulated filter state.

**Request Body:**

```json
{
  "user_input": "plumbing companies in London with more than 50 employees",
  "conv_id": "unique-session-id"
}
```

| Field        | Type   | Required | Description                              |
|-------------|--------|----------|------------------------------------------|
| `user_input` | string | Yes      | Natural-language user query              |
| `conv_id`    | string | Yes      | Unique conversation/session identifier   |

**Response:**

```json
{
  "conv_id": "unique-session-id",
  "conversation_response": [
    {
      "content1": "I found plumbing companies in London with 50+ employees...",
      "followUpQuestion": "Would you like to filter by revenue as well?"
    }
  ],
  "filter_response": [
    {
      "filter_name": "sub_industry",
      "include": ["Plumbing"],
      "exclude": []
    },
    {
      "filter_name": "location",
      "include": [{"city": "London"}],
      "exclude": []
    }
  ]
}
```

---

### 2. `POST /global/global_ai_job_title`

Matches a free-text job title query to canonical job titles using FAISS vector similarity search.

**Request Body:**

```json
{
  "user_input": "senior software engineer"
}
```

| Field        | Type   | Required | Description            |
|--------------|--------|----------|------------------------|
| `user_input` | string | Yes      | Job title search query |

**Response:** Returns matched canonical job titles with include/exclude classification.

---

### 3. `POST /global/subindustry_suggestion`

Classifies free-text business descriptions into structured sectors, industries, and sub-industries.

**Request Body:**

```json
{
  "user_input": "electric vehicle manufacturing"
}
```

| Field        | Type          | Required | Description                                     |
|--------------|---------------|----------|-------------------------------------------------|
| `user_input` | string        | Yes      | Business activity description                   |

**Response:**

```json
{
  "sectors": { "include": ["Manufacturing"], "exclude": [] },
  "industries": { "include": ["Automotive"], "exclude": [] },
  "sub_industry": { "include": ["Electric Vehicle Manufacturing"], "exclude": [] }
}
```

---

### 4. `POST /global/transcribe`

Transcribes an uploaded audio file to text using Google Web Speech API.

**Request:** Multipart form upload with field name `audio` (`.wav` format recommended).

```
Content-Type: multipart/form-data
```

**Response:**

```json
{
  "success": true,
  "text": "I need plumbing companies in Manchester"
}
```

---

## Environment Variables

Create a `.env` file in the project root with the following variables:

| Variable            | Description                                  | Default                      |
|---------------------|----------------------------------------------|------------------------------|
| `HOST`              | Server bind address                          | `127.0.0.1`                  |
| `PORT`              | Server port                                  | `5006`                       |
| `LLMAPIURL`         | OpenAI-compatible LLM API endpoint           | —                            |
| `LLMMODEL`          | LLM model name                               | `gpt-4.1-mini`               |
| `OPENAIAPIKEY`      | API key for the LLM service                  | —                            |
| `LANGFUSEPUBLICKEY` | Langfuse public key (observability)          | —                            |
| `LANGFUSESECRETKEY` | Langfuse secret key (observability)          | —                            |
| `LANGFUSEBASEURL`   | Langfuse host URL                            | `https://cloud.langfuse.com` |
| `MONGODB_URI`       | MongoDB connection string                    | —                            |
| `REDIS_URL`         | Redis connection string                      | —                            |

---

## Setup & Execution

### Prerequisites

- **Python 3.10+**
- **MongoDB** instance (for session persistence)
- **Redis** instance (for caching)
- Access to an **OpenAI-compatible LLM API**

### 1. Clone the repository

```bash
git clone <repository-url>
cd mcp_server_global
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
# Edit .env with your actual credentials and connection strings
```

### 5. (Optional) Set up mTLS certificates

If your LLM endpoint requires mutual TLS, place the following files under `mtls/llm/`:

```
mtls/llm/
├── ca.crt        # CA certificate
├── client.crt    # Client certificate
└── client.key    # Client private key
```

The application automatically detects and uses these certificates when present.

### 6. Run the server

```bash
python api.py
```

The server starts on `http://127.0.0.1:3080` by default (configurable via `HOST` and `PORT` environment variables).

You can also run with Uvicorn directly for more control:

```bash
uvicorn api:app --host 0.0.0.0 --port 3080 --reload
```

### 7. Access API documentation

FastAPI auto-generates interactive API docs:

- **Swagger UI:** [http://127.0.0.1:3080/docs](http://127.0.0.1:3080/docs)
- **ReDoc:** [http://127.0.0.1:3080/redoc](http://127.0.0.1:3080/redoc)

---

## Key Components

### Orchestrator (`src/agent/orchestrator.py`)

The central intelligence layer. It uses an LLM to analyze user queries and generates a JSON execution plan that maps to the available extraction tools. Tools are executed concurrently via `asyncio.gather()`, and results are combined into a unified filter response.

### Extraction Tools (`src/tools/`)

Nine specialized tools that each handle a specific filter domain:

| Tool                                  | Domain                                                    |
|---------------------------------------|-----------------------------------------------------------|
| `global_classify_subsector`           | Business activity → Sectors / Industries / Sub-industries |
| `global_match_job_title`              | Free-text → Canonical job titles (FAISS)                  |
| `global_extract_company_size_rev`     | Employee count & revenue ranges                           |
| `global_extract_funding`              | Funding amount, type, date, rounds                        |
| `global_extract_location`             | City, country, postcode, location type                    |
| `global_extract_company_info`         | Company name, type, website, phone, email                 |
| `global_extract_marketing_touchpoint` | Emailable, phoneable, mailable flags                      |
| `global_extract_contact_info`         | Contact name, job title details                           |
| `global_extract_signals`              | Intent data score, category, hiring trends                |

### AI Modules (`src/global_data/`)

- **AI_Jobtitle:** Uses FAISS vector search with pre-computed embeddings to match free-text job titles to canonical forms. Supports include/exclude classification via LLM.
- **AI_Subsector:** Uses an LLM with curated sector/industry/sub-industry reference data and inverted SIC indices to classify business descriptions.

### Caching & Persistence

- **Redis** — Two-level caching: request-level (full query + history hash) and tool-level (individual tool call arguments) with configurable TTL.
- **MongoDB** — Stores conversation sessions including chat history and accumulated filter state with automatic merging of new filters.

### Observability

- **Langfuse** integration for LLM call tracing and monitoring (configured via environment variables).
- File-based and console logging output to `src/logs/`.

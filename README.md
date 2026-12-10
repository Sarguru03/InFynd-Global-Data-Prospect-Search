# InFynd Global MCP Server

An AI-powered **FastAPI** microservice that acts as the backend orchestrator for the InFynd Global Business Database. It receives natural-language user queries, decomposes them into structured filter operations via an LLM-driven orchestrator, and returns enriched, categorised business data filters along with conversational responses.

---

## Table of Contents

- [Deployment on a Linux VM](#deployment-on-a-linux-vm)
- [API Endpoints](#api-endpoints)
- [Project Structure](#project-structure)
- [Architecture Overview](#architecture-overview)
- [Locust API Load Checks](#locust-api-load-checks)
- [Environment Variables](#environment-variables)
- [Setup & Execution](#setup--execution)
- [Key Components](#key-components)

## Deployment on a Linux VM

These steps deploy the API on one Linux VM, using either local Docker services or externally managed MongoDB and Redis. Use a reverse proxy such as Nginx or a cloud load balancer for HTTPS and external traffic.

1. Install Git, Python 3.10 through 3.14 with `venv` support, and Node.js/npm. Install Docker Engine only if you plan to run MongoDB or Redis locally; enable and start Docker in that case. Install PM2 with `npm install --global pm2`. Ensure the VM has outbound access to install Python packages and reach your configured LLM provider and any external data services.
2. Clone the repository and configure the application:

   ```bash
   git clone <repository-url> InFynd-Global-Data-Prospect-Search
   cd InFynd-Global-Data-Prospect-Search
   cp .env.example .env
   nano .env
   ```

   Set the production LLM credentials and database name. Set `AIMONGOURI` and `REDIS_URL` (or `REDIS_HOST`, `REDIS_PORT`, and `REDIS_DB`) to your managed data services to run without Docker. Keep `HOST=localhost` when a reverse proxy on the same VM will forward requests to the API. When using local Docker services, the launcher publishes Redis on `REDIS_PORT` (default `6379`) and MongoDB on `27017`; restrict those ports to trusted private networks with the host and cloud firewalls. Do not expose the database or cache ports to the public internet.
3. Start the app once in the foreground to let the launcher create its virtual environment, install dependencies, start the containers, and confirm the API starts:

   ```bash
   ./runall.sh
   ```

   From a second shell on the VM, check `http://localhost:3080/docs`. Stop the foreground process with `Ctrl+C` after confirming it starts.
4. Run it under PM2 and configure restart after reboot:

   ```bash
   pm2 start ./runall.sh --name infynd-global-ai-prospect-search --interpreter bash
   pm2 startup
   pm2 save
   pm2 status
   ```

   Run the command printed by `pm2 startup` with the required system permissions. PM2 keeps the launcher and API running; Docker is configured to restart the Redis and MongoDB containers.
5. Configure the reverse proxy to forward HTTPS requests to `http://localhost:3080`, then allow inbound HTTPS in the firewall. Keep the API port private if all external traffic should pass through the proxy. API documentation is available at `/docs` and `/redoc` unless disabled by your deployment configuration.

For a later release, update the checkout and restart the process:

```bash
git pull
pm2 restart infynd-global
```

`runall.sh` detects changes to `requirements.txt` and refreshes the virtual environment dependencies on restart.

---

## API Endpoints

The server exposes the following endpoints (default base path: `/global`):
Request/response examples covering the endpoints and classifier scenarios are also available in [api_sample_outputs.json](api_sample_outputs.json). Those samples use deterministic test doubles for model-backed services.

The examples below assume the API is running at `http://localhost:5006`. Change the URL if your server uses a different host or port.

### 1. `POST /global/global_chat`

Main conversational endpoint. Accepts a natural-language query, runs the orchestrator to extract structured filters, and returns both a conversational response and the accumulated filter state.

**Request Body:**

```json
{
  "user_input": "food & beverages companies in London",
  "conv_id": "unique-session-id"
}
```

| Field        | Type   | Required | Description                              |
|-------------|--------|----------|------------------------------------------|
| `user_input` | string | Yes      | Natural-language user query              |
| `conv_id`    | string | Yes      | Unique conversation/session identifier   |

**cURL:**

```bash
curl -X POST 'http://localhost:5006/global/global_chat' \
  -H 'Content-Type: application/json' \
  -d '{"user_input":"Find food and beverage companies in London, England, United Kingdom.","conv_id":"readme-demo-session"}'
```

Use a unique `conv_id` for each new conversation. Reuse it to continue that conversation.

**Response:**

```json
{
  "conv_id": "unique-session-id",
  "conversation_response": [
    {
      "content1": "<p>I’ve applied the food and beverage industry filter for companies in London.</p>",
      "followUpQuestion": "<p>Would you like to narrow the search by company size or revenue?</p>"
    }
  ],
  "filter_response": [
    {
      "column_name": "office_country",
      "inclusion": ["United Kingdom"],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "office_state",
      "inclusion": ["England"],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "office_county",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "office_city",
      "inclusion": ["London"],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "office_postcode",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "office_location_type",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "hq_country",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "hq_state",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "hq_county",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "hq_city",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "contact_country",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "contact_state",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "contact_county",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "contact_city",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "company_employee_range",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "company_revenue_range",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "company_name",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "website_url",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "company_type",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "company_sic_code",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "company_primary_phone",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "company_primary_email",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "Products_&_services",
      "value": null
    },
    {
      "column_name": "contact_full_name",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "contact_job_title",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "contact_job_function",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "contact_job_level",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "contactability",
      "inclusion": [],
      "operator": "AND",
      "reasoning": []
    },
    {
      "column_name": "company_sector",
      "inclusion": ["Accommodation and Food Services"],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "company_industry",
      "inclusion": ["Food & Beverages", "Food and Beverage Services", "Food and Beverages"],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "industry_keyword",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "intent_category",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    },
    {
      "column_name": "intent_topic",
      "inclusion": [],
      "exclusion": [],
      "reasoning": []
    }
  ]
}
```

`filter_response` includes all 33 active filter columns. Company name and website are separate filters: `company_name` contains the company name, and `website_url` contains its website or domain. Other company detail filters are `company_type` (legal structure), `company_sic_code` (SIC classification), `company_primary_phone`, and `company_primary_email`. `Products_&_services` is `Product`, `Services`, or `Solutions` only when the user explicitly asks for one of those business-model types; otherwise its `value` is `null`. In particular, "professional services companies" alone does not select `Services`. Other unrequested filters contain their default empty values; `contactability` uses the special structure shown above. Intent signals are returned in `intent_category` and `intent_topic`: a direct category request populates only `intent_category`, while a matched topic/value populates both fields.

---

### 2. `POST /global/industry_filter`

Classifies company activity using `AI_Industry/config/sector 1.json`, which contains each sector and its nested industry labels. This endpoint response contains `include` and `exclude` arrays only; it does not return reasoning. If a query matches multiple equivalent industry labels in the catalog, all are returned.

**Request Body:**

```json
{"user_input": "companies in food & beverages"}
```

**cURL:**

```bash
curl -X POST 'http://localhost:5006/global/industry_filter' \
  -H 'Content-Type: application/json' \
  -d '{"user_input":"companies in food & beverages"}'
```

**Response:**

```json
{
  "company_sector": {"include": ["Accommodation and Food Services"], "exclude": []},
  "company_industry": {
    "include": ["Food & Beverages", "Food and Beverage Services", "Food and Beverages"],
    "exclude": []
  },
  "industry_keyword": {"include": [], "exclude": []}
}
```

---

### 3. `POST /global/location_filter`

Extracts location filters and validates countries, states, and cities against `AI_Location/Config/country_state_city.json`, plus UK county labels from `AI_Location/Config/uk_counties.json`. A city or state name adds all matching catalog parent countries and states using the same include/exclude direction; when the query names a parent, matches are limited to that context. If an unqualified name matches both a UK county and a city, both are included; UK country or state context selects the county match, while a named non-UK parent selects matching cities. County filters use `office_county`, `hq_county`, or `contact_county`; a positive county selection also includes United Kingdom in the matching country field. Excluding a county excludes only that county so other UK counties remain eligible. This applies to office, HQ, and contact scopes.

**Request Body:**

```json
{"user_input": "companies in Seattle"}
```

**cURL:**

```bash
curl -X POST 'http://localhost:5006/global/location_filter' \
  -H 'Content-Type: application/json' \
  -d '{"user_input":"companies in Seattle"}'
```

**Response:**

```json
[
  {"column_name": "office_country", "inclusion": ["United States"], "exclusion": [], "reasoning": []},
  {"column_name": "office_state", "inclusion": ["Washington"], "exclusion": [], "reasoning": []},
  {"column_name": "office_city", "inclusion": ["Seattle"], "exclusion": [], "reasoning": []}
]
```

For a UK county request such as `UK companies in Oxfordshire, excluding Kent`, the location filters include `United Kingdom` and `Oxfordshire`, with `Kent` in the county exclusion list. The country is not excluded, so other UK counties remain eligible.

---

### 4. `POST /global/jobtitle_suggestion`

Suggests contact job titles and maps seniority and function to the supplied job-title configuration lists.

**Request Body:**

```json
{"user_input": "senior data engineers, excluding managers"}
```

**cURL:**

```bash
curl -X POST 'http://localhost:5006/global/jobtitle_suggestion' \
  -H 'Content-Type: application/json' \
  -d '{"user_input":"senior data engineers, excluding managers"}'
```

**Response:**

```json
{
  "contact_job_title": {"include": [], "exclude": [], "reasoning": []},
  "contact_job_level": {"include": ["Senior"], "exclude": ["Manager"], "reasoning": []},
  "contact_job_function": {"include": ["Data Engineering"], "exclude": [], "reasoning": []}
}
```

When both job level and function can be classified, `contact_job_title` is left empty. The title is returned as a fallback when the query cannot be classified into both.

---

### 5. `POST /global/signals_filter`

Extracts intent categories and topics from `AI_Signals/config/dropdown_signals_cleaned.json`. A direct category request returns the category only. A requested topic or matched catalog value returns both its topic and parent category. In `global_chat`, signal extraction requires explicit intent/signal/topic wording; a plain query such as “Artificial Intelligence companies” stays on the company industry classifier.

**Request Body:**

```json
{"user_input": "Show companies researching retrieval augmented generation"}
```

**cURL:**

```bash
curl -X POST 'http://localhost:5006/global/signals_filter' \
  -H 'Content-Type: application/json' \
  -d '{"user_input":"Show companies researching retrieval augmented generation"}'
```

**Response:**

```json
{
  "intent_category": {"include": ["Artificial Intelligence"], "exclude": []},
  "intent_topic": {"include": ["Large Language Models"], "exclude": []}
}
```

---

### 6. `POST /global/transcribe`

Transcribes an uploaded audio file to text using Google Web Speech API.

**Request:** Multipart form upload with field name `audio` (`.wav` format recommended).

```
Content-Type: multipart/form-data
```

**cURL:** Replace `/path/to/audio.wav` with the path to an audio file on your machine. `curl` sets the multipart content type automatically.

```bash
curl -X POST 'http://localhost:5006/global/transcribe' \
  -F 'audio=@/path/to/audio.wav;type=audio/wav'
```

**Response:**

```json
{
  "success": true,
  "text": "I need plumbing companies in Manchester"
}
```

---

## Project Structure

```
mcp_server_global/
├── api.py                          # FastAPI application & endpoint definitions
├── requirements.txt                # Python dependencies
├── .gitignore
└── src/
    ├── __init__.py
    ├── agent/
    │   └── orchestrator.py         # LLM-based JSON planner & tool executor
    ├── global_data/
    │   ├── AI_Industry/
    │   │   ├── __init__.py                 # Public classifier interface
    │   │   ├── industry_classifier.py      # Sector/industry classification
    │   │   ├── config/                     # sector 1.json: sectors with nested industries
    │   │   └── prompts/                    # Industry classification prompt
    │   ├── AI_Location/
    │   │   ├── __init__.py                 # Public classifier interface
    │   │   ├── location_classifier.py      # Location hierarchy extraction
    │   │   ├── Config/                     # Country/state/city data and UK county labels
    │   │   └── prompts/                    # Location extraction prompt
    │   ├── AI_Jobtitle/                    # Job-title suggestion interface and level/function data
    │   ├── AI_Signals/                     # Intent category/topic catalog and classifier
    │   └── prompts/                        # Conversation and company identifier prompts
    │       ├── conversation_prompt.jinja2
    │       └── identifier.jinja2
    ├── tools/                      # Individual extraction tools
    │   ├── chat.py                 # Conversation response generator
    │   ├── combine.py              # Result aggregator
    │   ├── company_info.py         # Company name, type, website extraction
    │   ├── company_size_rev.py     # Employee size & revenue extraction
    │   ├── contact.py              # Contact info extraction
    │   ├── industry.py             # Industry classification wrapper
    │   ├── job_title.py            # Job title matching wrapper
    │   ├── location.py             # Location extraction wrapper
    │   ├── contactability.py      # Company/contact contactability extraction
    │   ├── products_services.py    # Explicit Product/Services/Solutions business model
    │   └── signals.py              # Intent category/topic extraction tool
    ├── prompts/                    # Jinja2 prompt templates for LLM tools
    │   ├── company_size_rev.jinja2
    │   ├── contact.jinja2
    │   ├── contactability.jinja2
    ├── utils/
    │   ├── llm.py                  # Async OpenAI client with Langfuse
    │   ├── mongo_handler.py        # MongoDB session CRUD & filter merging
    │   ├── redis_handler.py        # Redis caching with deterministic key generation
    │   └── audio.py                # Speech-to-text transcription utility
    └── logs/                       # Runtime log output directory
```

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
│  │ Industry   │ │ Job Title│ │ Location / Size│  │
│  │ Classifier │ │ Matcher  │ │ Other filters │  │
│  └────────────┘ └──────────┘ └────────────────┘  │
└──────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────┐     ┌───────────┐
│  Redis (Cache)   │     │  MongoDB   │  (Session persistence)
└──────────────────┘     └───────────┘
```

---

## Locust API Load Checks

`locustfile.py` exercises all six endpoints with 30 scenarios per virtual user: 16 `global_chat` cases, three each for industry, location, job-title, and signals, and two transcription inputs. The signal cases check direct category selection, direct topic selection, and value-to-topic matching, and verify that “Artificial Intelligence companies” stays on the industry path. These also cover canonical industry matches and keyword fallback, country/state/city location hierarchies, classified and fallback job-title results, and short and longer audio uploads. The commands below use port `5006`; set `--host` to the port where your API is actually listening if it differs.

The checks verify that every active filter column is present in `global_chat`, expected filters are populated, job titles are omitted when both level and function classify, and contactability contains **only** the values explicitly requested. Queries that do not ask for contactability must return an empty `contactability.inclusion` list.

Install Locust in the project virtual environment:

```bash
venv/bin/python -m pip install locust
```

Start the API in one terminal:

```bash
./runall.sh
```

Run a small headless check in another terminal:

```bash
mkdir -p reports
venv/bin/locust -f locustfile.py \
  --host http://localhost:5006 \
  --users 1 \
  --spawn-rate 1 \
  --headless \
  --html reports/locust-report.html \
  --csv reports/locust
```

Each virtual user runs all 30 scenarios once and then stays idle. Wait for `[locust] Completed all 30 API scenarios` in the terminal, then press `Ctrl+C` to stop the run and write the reports. Increase `--users` to run multiple complete scenario suites concurrently.

For the interactive web tracker, start Locust **without** `--headless`:

```bash
venv/bin/locust -f locustfile.py \
  --host http://localhost:5006 \
  --html reports/locust-report.html \
  --csv reports/locust
```

Open [http://localhost:8089](http://localhost:8089), enter `1` user and `1` user per second, then start the test. Wait for `[locust] Completed all 30 API scenarios` in the terminal and stop the test from the web UI to write the reports.

After stopping, open `reports/locust-report.html` in a browser to view request counts, failures, response times, and percentiles. CSV statistics are written to `reports/locust_*.csv`. The first live request and response from each scenario are saved to `reports/locust-api-responses.json`; set `LOCUST_JSON_REPORT` to choose another path. Each case checks its HTTP response shape and the scenario-specific expected output. The scenarios use the configured LLM and speech services, so start with a small user count.

If model-backed routes fail with `429 insufficient_quota` (or return empty classifier results), check that the provider configured by `OPENAI_LLM_URL` and `OPENAIAPIKEY` has available credits, then restart the API and rerun Locust. A `200` response with empty classification fields can also indicate that the LLM request failed and the endpoint returned its fallback result.

---

## Environment Variables

Create `.env` in the project root. `runall.sh` requires this file. Services configured on `localhost` are started in Docker; remote MongoDB and Redis services are used directly without Docker.

| Variable            | Description                                  | Default                      |
|---------------------|----------------------------------------------|------------------------------|
| `HOST`              | Server bind address                          | `localhost`                  |
| `PORT`              | Server port                                  | `3080`                       |
| `OPENAI_LLM_URL`    | OpenAI-compatible LLM API endpoint           | —                            |
| `OPENAI_LLM_MODEL`  | OpenAI-compatible API model                  | configured in `.env`               |
| `FALLBACK_OPENAI_LLM_MODEL` | Model used when falling back from Bedrock | same as `OPENAI_LLM_MODEL` |
| `OPENAIAPIKEY`      | API key for the LLM service                  | —                            |
| `LLM_fallback`      | Whether to call OpenAI if the primary Bedrock request fails (`true`/`false`) | `false` |
| `LANGFUSEPUBLICKEY` | Langfuse public key (observability)          | —                            |
| `LANGFUSESECRETKEY` | Langfuse secret key (observability)          | —                            |
| `LANGFUSEBASEURL`   | Langfuse host URL                            | `https://cloud.langfuse.com` |
| `AIMONGOURI`        | MongoDB connection string                    | `mongodb://localhost:27017`  |
| `DATABASENAME`      | MongoDB database name                        | required                     |
| `MONGO_MIN_POOL_SIZE` | Minimum MongoDB connections per server     | `0`                          |
| `MONGO_MAX_POOL_SIZE` | Maximum MongoDB connections per server     | `100`                        |
| `REDIS_URL`         | Redis URL, including credentials and database when provided | unset (uses host settings) |
| `REDIS_HOST`        | Redis hostname                               | `localhost`                  |
| `REDIS_PORT`        | Redis port                                   | `6379`                       |
| `REDIS_DB`          | Redis database number                        | `1`                          |
| `REDIS_USERNAME`   | Redis ACL username (optional)                | unset                        |
| `REDIS_PASSWORD`   | Redis password (optional)                    | unset                        |

When `LLM_fallback=true`, a failed Bedrock request is retried through the OpenAI-compatible endpoint. When `false`, the Bedrock error is returned without a second model call. If Bedrock is not configured, the OpenAI-compatible endpoint remains the primary provider. Restart the API after changing this setting.

The Redis handler reads its connection settings from `.env`. Set `REDIS_URL` for a hosted Redis service (for example, `rediss://username:password@redis.example.com:6380/1`); when set, it takes precedence over the individual Redis settings. Otherwise configure `REDIS_HOST`, `REDIS_PORT`, `REDIS_DB`, and optional ACL credentials. `runall.sh` maps its local Redis container to `REDIS_PORT` (default `6379`) when Redis is configured on localhost. A remote Redis URL or hostname is used directly, without a local Redis container. Username and password are for a Redis service that has ACL authentication enabled; the local container starts without authentication.

MongoDB connection pooling is controlled by `MONGO_MIN_POOL_SIZE` and `MONGO_MAX_POOL_SIZE`. The defaults (`0` and `100`) match the MongoDB driver's defaults. The pool limit applies per MongoDB server; set these values according to the database service's connection limits and the number of API instances.

---

## Setup & Execution

### Prerequisites

- **Python 3.10–3.14**
- **Docker** with its daemon running when MongoDB or Redis is configured on localhost
- Access to an **OpenAI-compatible LLM API**

### 1. Clone the repository

```bash
git clone <repository-url>
cd mcp_server_global
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and set the LLM endpoint, model, and API key for your provider. Set the MongoDB database name as needed, and add Langfuse or Bedrock settings only if you use those services. Keep `.env` private; it is excluded from Git. The launcher creates `venv`, installs `requirements.txt` when needed, starts Docker containers for services configured on localhost, and launches the API. If both database services are remote, Docker is not required.

### 3. Start the server

```bash
./runall.sh
```

The first launch needs access to Python packages and, for local services, Docker images. By default the script starts Redis on `REDIS_PORT` (default `6379`) and MongoDB on port `27017`; those ports must be available. If `AIMONGOURI` and `REDIS_URL` or `REDIS_HOST` point to remote services, the launcher does not require Docker.

The server starts on `http://localhost:3080` by default (configurable via `HOST` and `PORT` environment variables). To keep it running under PM2, use `pm2 start ./runall.sh --name "infynd-mcp-server"`.

If Redis and MongoDB are already running and dependencies are installed, you can run Uvicorn directly:

```bash
uvicorn api:app --host localhost --port 3080 --reload
```

### 4. Access API documentation

FastAPI auto-generates interactive API docs:

- **Swagger UI:** [http://localhost:3080/docs](http://localhost:3080/docs)
- **ReDoc:** [http://localhost:3080/redoc](http://localhost:3080/redoc)

## Key Components

### Orchestrator (`src/agent/orchestrator.py`)

The central intelligence layer. It uses an LLM to analyze user queries and generates a JSON execution plan that maps to the available extraction tools. Tools are executed concurrently via `asyncio.gather()`, and results are combined into a unified filter response.

### Extraction Tools (`src/tools/`)

Nine specialized tools that each handle a specific filter domain:

| Tool                                  | Domain                                                    |
|---------------------------------------|-----------------------------------------------------------|
| `global_classify_industry`             | Business activity → Sectors / Industries / industry keywords |
| `global_match_job_title`              | Free-text → LLM-generated job title suggestions           |
| `global_extract_company_size_rev`     | Employee count & revenue ranges                           |
| `global_extract_location`             | Country/state/city hierarchy and location scope           |
| `global_extract_company_info`         | Company name, type, website, phone, email                 |
| `global_extract_products_services`    | Explicit Product / Services / Solutions business model    |
| `global_extract_contactability` | Company/contact contactability values                    |
| `global_extract_contact_info`         | Contact name, job title details                           |
| `global_extract_signals`               | Explicit intent category/topic filters                    |

### AI Modules (`src/global_data/`)

- **AI_Industry:** Sends only `sector 1.json` to the LLM. That file nests canonical industries under sectors, allowing the classifier to return matching industry labels and an unambiguous parent sector. Industry filter responses omit reasoning fields.
- **AI_Location:** Uses the supplied country/state/city JSON data and distinct UK county labels to validate location results and return the requested hierarchy (UK county; country and state; or country, state, and city).
- **AI_Jobtitle:** Provides LLM-generated job-title suggestions; level and function values use the supplied JSON lists.

### Caching & Persistence

- **Redis** — Two-level caching: request-level (full query + history hash) and tool-level (individual tool call arguments) with configurable TTL.
- **MongoDB** — Stores conversation sessions including chat history and accumulated filter state with automatic merging of new filters.

### Observability

- **Langfuse** integration for LLM call tracing and monitoring (configured via environment variables).
- File-based and console logging output to `src/logs/`.

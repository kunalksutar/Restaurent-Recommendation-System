# Connoisseur Companion

> A production-grade, multi-agent AI system for personalised restaurant and recipe recommendations — powered entirely by local Ollama models, a multimodal ChromaDB vector index, and an MCP-based tool architecture.

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://www.python.org/downloads/release/python-3110/)
[![Ollama](https://img.shields.io/badge/LLM-Ollama%20%7C%20llama3.2%3A3b-black?logo=ollama)](https://ollama.com)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-orange)](https://www.trychroma.com/)
[![FastMCP](https://img.shields.io/badge/Protocol-FastMCP-purple)](https://github.com/jlowin/fastmcp)
[![Gradio](https://img.shields.io/badge/UI-Gradio-ff7f0e)](https://www.gradio.app/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Multi-Agent Pipeline](#multi-agent-pipeline)
  - [Agent Descriptions](#agent-descriptions)
  - [Agent Interaction Model](#agent-interaction-model)
- [RAG Pipeline](#rag-pipeline)
  - [Vector Databases](#vector-databases)
  - [Embeddings](#embeddings)
  - [Metadata Filtering](#metadata-filtering)
  - [Multimodal Retrieval](#multimodal-retrieval)
  - [Similarity Fusion Ranking](#similarity-fusion-ranking)
- [MCP Architecture](#mcp-architecture)
- [Intent Classification & Routing](#intent-classification--routing)
- [JSON Validation & Auto-Repair Pipeline](#json-validation--auto-repair-pipeline)
- [Development Process](#development-process)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Setup & Installation](#setup--installation)
- [Makefile Reference](#makefile-reference)
- [Testing](#testing)
- [Future Improvements](#future-improvements)

---

## Overview

Connoisseur Companion is a fully local, multi-agent AI recommendation system for California restaurants and recipes. It accepts natural language user queries, classifies intent, extracts dining preferences, runs a six-agent reasoning pipeline, and returns personalised, well-reasoned recommendations — all without any cloud API dependency.

**The problem it solves:** Generic restaurant discovery tools return popularity-ranked lists with no personalisation. This system builds a structured user profile from stated preferences, retrieves semantically relevant candidates from a multimodal vector index, runs parallel expert analysis (trends, cuisine style, nutrition), and synthesises the results into contextually reasoned recommendations that reflect the specific user's taste, dietary requirements, and dining context.

**Key properties:**
- **Fully local inference** — all LLM and embedding calls run via Ollama on the user's machine
- **Multimodal retrieval** — fuses text-based restaurant article search with image-based recipe retrieval
- **Structured agent communication** — six specialised agents communicate via a shared state dict, with a robust JSON repair pipeline ensuring reliable structured outputs
- **MCP-compliant tool exposure** — retrieval and workflow capabilities are exposed as typed MCP tools, consumable by any MCP-compatible client or host

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          app.py (Gradio UI)                         │
│                                                                     │
│  User Message → Intent Classifier → Route to:                       │
│    ├── [restaurant/recipe/both] → run_workflow() → Format & Return  │
│    └── [lookup/vibe/review]    → MCP ReAct Loop → Format & Return  │
└────────────────────────────┬────────────────────────────────────────┘
                             │ FastMCP stdio
┌────────────────────────────▼────────────────────────────────────────┐
│                         server.py (FastMCP)                         │
│                                                                     │
│  Tools:                                                             │
│    get_restaurant_info   recommend_by_vibe   get_review             │
│    search_restaurants    search_by_fusion    run_recommendation_workflow │
└──────┬───────────────────┬─────────────────────────────────────────┘
       │                   │
┌──────▼──────┐   ┌────────▼────────────────────────────────────────┐
│  retrieval/ │   │              workflow/orchestrator.py            │
│             │   │                                                  │
│  text.py    │   │  Phase 1 (seq)  → user_profile_generator        │
│  image.py   │   │  Phase 2 (seq)  → rag_retriever                 │
│  fusion.py  │   │  Phase 3 (par)  → food_trend_analyst            │
│  store.py   │   │                   food_style_expert              │
└──────┬──────┘   │                   nutrition_expert               │
       │          │  Phase 4 (seq)  → recommendation_expert          │
┌──────▼──────┐   └──────────────────────────┬───────────────────────┘
│  ChromaDB   │                              │
│             │   ┌───────────────────────── ▼──────────────────────┐
│  restaurant_│   │              agents/caller.py                   │
│  articles   │   │  call_agent() → ChatOllama → parse_json_with_   │
│  food_images│   │                              repair()           │
└─────────────┘   └─────────────────────────────────────────────────┘
                                              │
                              ┌───────────────▼──────────────────────┐
                              │         utils/                       │
                              │  llm.py          ChatOllama singleton │
                              │  json_utils.py   parse + LLM repair  │
                              └──────────────────────────────────────┘
```

---

## Multi-Agent Pipeline

The core recommendation engine is a **hybrid sequential-parallel** pipeline implemented in `workflow/`. A single shared state dictionary flows through all phases. Each node reads only the fields it needs and writes to its own exclusive output key, making Phase 3 safe for concurrent execution.

```mermaid
flowchart TD
    A([User Input]) --> B[Phase 1 · Sequential\nUser Profile Generator]
    B --> C[Phase 2 · Sequential\nRAG Retriever]
    C --> D1[Phase 3a · Parallel\nFood Trend Analyst]
    C --> D2[Phase 3b · Parallel\nFood Style Expert]
    C --> D3[Phase 3c · Parallel\nNutrition Expert]
    D1 --> E[Phase 4 · Sequential\nRecommendation Expert]
    D2 --> E
    D3 --> E
    E --> F([Top-5 Restaurants\nTop-5 Recipes])
```

Phase 3 uses Python's `ThreadPoolExecutor` with `max_workers=3`. Each Phase 3 node receives a shallow copy of the state to avoid read-write races; their exclusive output keys (`trend_analysis`, `style_analysis`, `nutrition_analysis`) are merged back into the main state after all three futures resolve.

---

### Agent Descriptions

| # | Agent Key | Role | Responsibility |
|---|---|---|---|
| 1 | `user_profile_generator` | User Profile Generator | Parses raw dining history and stated preferences into a structured JSON profile |
| 2 | `rag_retriever` | RAG Retriever | Simulates vector DB retrieval; returns diverse restaurant and recipe candidate lists |
| 3 | `food_trend_analyst` | Food Trend Analyst | Identifies 3–5 current culinary trends present in the retrieved candidates |
| 4 | `food_style_expert` | Food Style Expert | Analyses cuisine types, flavour profiles, and cooking techniques |
| 5 | `nutrition_expert` | Nutrition Expert | Flags allergens, evaluates dietary compliance, highlights nutritional strengths |
| 6 | `recommendation_expert` | Recommendation Expert | Synthesises all agent outputs into final top-5 restaurant and top-5 recipe picks |

---

#### Agent 1 — User Profile Generator

- **Input:** Raw user activity string (visit history, social posts, stated preferences)
- **Output:** Structured JSON profile
  ```json
  {
    "favorite_cuisines": ["Vegan", "Mediterranean"],
    "dietary_restrictions": ["Vegan", "Gluten-Free"],
    "dining_occasions": ["casual", "outdoor"],
    "price_range": "$$",
    "adventurousness_score": 7,
    "flavor_preferences": ["fresh", "earthy"],
    "summary": "Health-conscious diner who favours plant-based Mediterranean food."
  }
  ```
- **Downstream impact:** All other agents receive or are influenced by this profile.

#### Agent 2 — RAG Retriever

- **Input:** User profile JSON from Agent 1
- **Output:** JSON with `restaurants` (list of 20) and `recipes` (list of 20), each with name, cuisine, price, rating, and description
- **Note:** In the current architecture this agent simulates retrieval via LLM reasoning. The `retrieval/` package provides the actual Chroma-backed retrieval used by the MCP tools.

#### Agent 3 — Food Trend Analyst *(Phase 3, parallel)*

- **Input:** First 5 retrieved restaurants and recipes
- **Output:** `{"trends": [{"name": str, "description": str, "relevance": str}]}`
- **Purpose:** Ensures recommendations feel culturally timely, not dated.

#### Agent 4 — Food Style Expert *(Phase 3, parallel)*

- **Input:** User profile + first 5 restaurants and recipes
- **Output:** `{"dominant_cuisines": [], "flavor_profiles": [], "cooking_techniques": [], "cuisine_diversity_score": int, "summary": str}`
- **Purpose:** Maps flavour-profile compatibility between user preferences and candidates.

#### Agent 5 — Nutrition Expert *(Phase 3, parallel)*

- **Input:** User profile + first 5 restaurants and recipes
- **Output:** `{"compliant_items": [], "flagged_items": [], "nutritional_highlights": []}`
- **Purpose:** Adds a dietary safety layer before final synthesis.

#### Agent 6 — Recommendation Expert

- **Input:** All Phase 1–3 outputs (profile, candidates, trends, styles, nutrition)
- **Output:** `{"restaurants": [{"name": str, "reasoning": str}], "recipes": [{"name": str, "reasoning": str}]}`
- **Purpose:** Produces the final user-facing output in a warm, conversational tone.

---

### Agent Interaction Model

Agents do not call each other directly. They communicate exclusively through the **shared state dictionary** managed by `workflow/orchestrator.py`. Each node function:

1. Reads its required fields from `state`
2. Calls `call_json_agent()` which invokes the LLM and runs JSON parsing + repair
3. Writes its output to its designated state key
4. Returns the updated state

This design makes nodes independently testable and Phase 3 parallelisable without locking.

---

## RAG Pipeline

### Vector Databases

The system uses **ChromaDB** with two persistent collections stored under `~/chroma_multimodal`:

| Collection | Content | Embedding model | Dimensions |
|---|---|---|---|
| `restaurant_articles` | Restaurant text descriptions, cuisine, location, vibe metadata | `nomic-embed-text` (Ollama) | 768 |
| `food_images` | Moondream-generated captions of recipe images | `mxbai-embed-large` (Ollama) | 1024 |

Both collections are built once by running notebooks 01–03. The production `retrieval/store.py` loads them lazily on first access and caches them for the lifetime of the process.

### Embeddings

All embeddings are computed locally via Ollama — no cloud embedding API is used.

| Model | Purpose | Collection |
|---|---|---|
| `nomic-embed-text` | Restaurant article text queries | `restaurant_articles` |
| `mxbai-embed-large` | Image caption embedding; cross-modal text queries | `food_images` |
| `moondream` | Vision model — describes food images into searchable text | Index build (NB03) |

Query vectors are L2-normalised before submission to Chroma to ensure cosine distance consistency with the index.

### Metadata Filtering

Chroma's `where` clause enables pre-retrieval filtering on structured metadata fields attached to each vector document. Example fields:

| Field | Example values | Used in |
|---|---|---|
| `location` | `"Pasadena"`, `"Oakland"` | `search_restaurants` tool |
| `cuisine` | `"Mediterranean"`, `"Vegan"` | future filters |
| `source` | `"restaurant"`, `"recipe_image"` | `search_by_fusion` tool |

Filters are applied **before** similarity ranking, so only compliant documents compete for the top-k slots.

### Multimodal Retrieval

`retrieval/image.py` implements a two-stage cross-modal retrieval pipeline:

```
Image file
    └─► moondream (vision model) ──► text caption
                                         └─► mxbai-embed-large ──► 1024-d vector
                                                                         └─► Chroma query
```

For text-to-image retrieval (used in fusion), the text query is encoded directly with `mxbai-embed-large`, placing it in the same embedding space as the stored image captions.

### Similarity Fusion Ranking

`retrieval/fusion.py` implements weighted multimodal score fusion:

**Step 1:** Retrieve top-k candidates from each modality independently.

**Step 2:** Convert Chroma distances to similarities:
```
similarity = 1.0 - distance
```

**Step 3:** Min-max normalise within each modality to `[0, 1]`:
```
norm(x) = (x - min) / (max - min)
```

**Step 4:** Compute weighted fused score:
```
fused = w_text × norm(text_sim) + w_img × norm(img_sim)
```

**Step 5:** Merge both candidate pools and sort descending by `fused`. Return top-n.

Default weights are `w_text=0.6, w_img=0.4`. Both weights and k values are exposed as parameters on the `search_by_fusion` MCP tool, allowing callers to tune modality emphasis per query.

---

## MCP Architecture

The system is structured around the **Model Context Protocol (MCP)** to cleanly separate tool definitions from the application layer.

```
┌─────────────────────┐          stdio          ┌──────────────────────┐
│     app.py          │  ◄────────────────────► │     server.py        │
│  (MCP Host / UI)    │   FastMCP Client (async) │   (FastMCP Server)   │
└─────────────────────┘                          └──────────┬───────────┘
                                                            │
                                              ┌─────────────▼────────────┐
                                              │   @mcp.tool() handlers   │
                                              │                          │
                                              │  get_restaurant_info     │
                                              │  recommend_by_vibe       │
                                              │  get_review              │
                                              │  search_restaurants      │
                                              │  search_by_fusion        │
                                              │  run_recommendation_     │
                                              │  workflow                │
                                              └──────────────────────────┘
```

### MCP Server (`server.py`)

Built with **FastMCP**. All tools are defined as regular Python functions decorated with `@mcp.tool()`. FastMCP automatically generates the JSON schema for each tool's parameters, making them discoverable by any MCP client.

| Tool | Description |
|---|---|
| `get_restaurant_info` | Name-based structured lookup against static JSON data |
| `recommend_by_vibe` | Keyword search over structured vibe tags and raw text |
| `get_review` | Fetch augmented user review by restaurant name |
| `search_restaurants` | Semantic similarity search via Chroma (`retrieval/text.py`) |
| `search_by_fusion` | Weighted multimodal fusion search (`retrieval/fusion.py`) |
| `run_recommendation_workflow` | Execute the full 6-agent pipeline and return recommendations |

### MCP Client (`client.py`)

A standalone stdio client that demonstrates all six tools. Can also be used for connection verification (`--verify-only` flag). All LLM sampling is fulfilled locally via Ollama.

### Application Layer (`app.py`)

The Gradio UI acts as an MCP host for lookup-style queries (vibe, name, review). For recommendation intents, it bypasses MCP and calls `run_workflow()` directly for lower latency. The `_chat_via_mcp()` function implements a ReAct tool-use loop: the Ollama LLM decides which tools to call, calls them via the MCP client, feeds results back into the message list, and repeats until it produces a plain text reply.

---

## Intent Classification & Routing

Every user message is classified into one of five intents before any retrieval or reasoning begins.

```mermaid
flowchart LR
    M([User Message]) --> IC[Intent Classifier\nllama3.2:3b]
    IC -->|restaurant| WF[run_workflow\ndirect call]
    IC -->|recipe| WF
    IC -->|both| WF
    IC -->|clarification| HELP[Static help\nmessage]
    IC -->|database| DB[Redirect to\nAdd tabs]
    WF --> FMT[format_recommendations]
    FMT --> R([Response])
    HELP --> R
    DB --> R
```

The classifier (`chatbot/intent.py`) sends the raw message to the LLM with a strict system prompt instructing it to return exactly one of the five labels. Any response not in `VALID_INTENTS` defaults to `'clarification'`.

After classification, preference extraction (`chatbot/preferences.py`) converts the free-text message into a structured dict (cuisines, dietary restrictions, occasion, price range, flavour descriptors) which is serialised into the workflow input string.

---

## JSON Validation & Auto-Repair Pipeline

LLMs do not reliably return valid JSON. `utils/json_utils.py` implements a layered defence strategy used by every agent call in the system.

```
LLM raw output
      │
      ▼
 extract_json_text()        ← strip ```json ... ``` markdown fences
      │
      ▼
  json.loads()
      │ success              fail
      ├────────────────────► return parsed value
      │
      ▼
  _build_repair_prompts()   ← construct targeted repair instruction
      │
      ▼
  _repair_via_llm()         ← ask LLM to fix only the syntax, preserve meaning
      │
      ▼
  json.loads()  (retry)
      │ success              fail after max_retries
      ├────────────────────► return parsed value
      │
      ▼
  raise JSONRepairError     ← caught by safe_parse_* wrappers
      │
      ▼
  return fallback           ← {} / [] / '' depending on context
```

**Key design decisions:**
- Repair prompts include the exact `JSONDecodeError` message so the LLM knows precisely what to fix
- The repair LLM is instructed to produce only raw JSON (no fences, no explanation) to prevent prompt injection and secondary parsing failures
- `max_retries=3` by default; configurable per call site
- Typed wrappers (`safe_parse_dict`, `safe_parse_list`, `safe_parse_str`) ensure callers never need to handle `None` and the workflow never crashes on a single malformed agent response

---

## Development Process

The project followed a deliberate **notebook-first, then productionise** methodology.

### Phase 1 — Prototyping in Notebooks

Eight Jupyter notebooks were used to develop, validate, and iterate on individual system components in isolation:

| Notebook | Purpose |
|---|---|
| `01_restaurant_data_preprocessing` | Parse and structure raw restaurant descriptions |
| `02_reviews_recipes_preprocessing` | Process reviews and recipe data; generate food images |
| `03_construct_multimodal_vector_index` | Build ChromaDB collections with Ollama embeddings |
| `04_retrieval_metadata_filtering` | Validate text retrieval, metadata filters, image-to-image search |
| `05_multimodal_similarity_fusion` | Prototype and tune the fusion ranking algorithm |
| `06_designing_agents` | Define agent configs, backstories, task schemas, system prompts |
| `07_multi_agent_workflow` | Wire all agents into the 4-phase pipeline; validate JSON repair |
| `08_chatbot_interface` | Build the Gradio UI prototype; validate intent classification end-to-end |

Each notebook was kept self-contained and executable independently, allowing components to be validated without running the full stack.

### Phase 2 — Modularisation into Production Code

Once notebook logic was stable, it was refactored into the production module structure with:

- **Dependency injection** (LLM singleton via `utils/llm.py` instead of global notebook variables)
- **Separation of concerns** (retrieval, agent logic, workflow, chatbot routing, formatting — all in separate packages)
- **Typed interfaces** (`RetrievalResult` namedtuple, `FusedResult` dataclass, full type hints throughout)
- **Error boundaries** (every agent call has a typed fallback; the workflow never crashes)
- **Testability** (all functions are pure or injectable; 66 unit tests with mocked LLM calls)

No notebook code was copy-pasted directly. Each module was rewritten from scratch using the notebook as a specification.

---

## Project Structure

```
Connoisseur-Companion/
│
├── agents/                         # Agent registry and LLM caller
│   ├── configs.py                  # AGENT_CONFIGS, TASK_CONFIGS, AGENT_PROMPTS
│   └── caller.py                   # call_agent(), call_json_agent()
│
├── retrieval/                      # Vector retrieval and fusion
│   ├── types.py                    # RetrievalResult namedtuple, unwrap_chroma()
│   ├── store.py                    # Lazy ChromaDB collection loader
│   ├── text.py                     # nomic-embed-text query + article retrieval
│   ├── image.py                    # moondream + mxbai-embed-large + image retrieval
│   └── fusion.py                   # Weighted multimodal score fusion
│
├── workflow/                       # Multi-agent pipeline
│   ├── nodes.py                    # 6 node functions (one per agent)
│   └── orchestrator.py             # run_workflow() + INITIAL_STATE
│
├── chatbot/                        # Chat routing and formatting
│   ├── intent.py                   # classify_intent() — 5-label classifier
│   ├── preferences.py              # extract_preferences(), build_workflow_input()
│   └── formatter.py                # format_recommendations(), static messages
│
├── utils/                          # Shared low-level utilities
│   ├── llm.py                      # Shared ChatOllama singleton (get_llm())
│   └── json_utils.py               # JSON parse + LLM repair pipeline
│
├── tests/                          # Unit test suite (66 tests)
│   ├── test_json_utils.py
│   ├── test_agents.py
│   ├── test_retrieval.py
│   ├── test_chatbot.py
│   └── test_workflow.py
│
├── NewNotebooks/                   # Development + prototyping notebooks (01–08)
│
├── app.py                          # Gradio application (entry point)
├── server.py                       # FastMCP server (6 tools)
├── client.py                       # MCP stdio client + demos
├── restaurant_data_management.py   # Standalone restaurant DB management CLI
│
├── .env                            # Local environment config (not committed)
├── requirements.txt                # Pinned production dependencies
└── Makefile                        # Development task runner
```

---

## Tech Stack

| Category | Technology | Purpose |
|---|---|---|
| **Language** | Python 3.11 | Core runtime |
| **LLM Inference** | [Ollama](https://ollama.com) + `llama3.2:3b` | All agent reasoning, intent classification, preference extraction, JSON repair |
| **Text Embeddings** | `nomic-embed-text` (Ollama) | Restaurant article vector index |
| **Image Embeddings** | `mxbai-embed-large` (Ollama) | Food image caption vector index |
| **Vision Model** | `moondream` (Ollama) | Food image → text caption (index build) |
| **Vector Database** | [ChromaDB](https://www.trychroma.com/) | Persistent multimodal vector store |
| **LLM Framework** | [LangChain](https://python.langchain.com/) + `langchain-ollama` | LLM invocation, message types, tool binding |
| **Tool Protocol** | [FastMCP](https://github.com/jlowin/fastmcp) / [MCP](https://modelcontextprotocol.io/) | Tool exposure, client–server communication |
| **Web UI** | [Gradio](https://www.gradio.app/) | 4-tab conversational interface |
| **Schema Validation** | [Pydantic](https://docs.pydantic.dev/) v2 | Data validation throughout MCP layer |
| **Concurrency** | `concurrent.futures.ThreadPoolExecutor` | Parallel Phase 3 agent execution |
| **Environment** | `python-dotenv` | Local config via `.env` |
| **Testing** | [pytest](https://pytest.org/) | 66 unit tests, fully mocked |
| **Formatting** | `black`, `isort` | Code style |
| **Linting** | `flake8` | Static analysis |

---

## Setup & Installation

### Prerequisites

- **Python 3.11** — required. Python 3.12+ may work but has not been tested with all ML dependencies. Python 3.13+ is not currently supported due to missing wheels for `torch` and `sentence-transformers`.
- **[Ollama](https://ollama.com/download)** — must be installed and running locally.
- **Git**

### 1. Clone the repository

```bash
git clone https://github.com/kunalksutar/Restaurent-Recommendation-System.git
cd Restaurent-Recommendation-System
```

### 2. Create a Python 3.11 virtual environment

```bash
python3.11 -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy the example and fill in any values you want to override:

```bash
cp .env.example .env   # if .env.example exists, otherwise create .env manually
```

The default `.env` values work out of the box for a standard Ollama local setup:

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2:3b
OLLAMA_TEXT_EMBEDDING_MODEL=nomic-embed-text
OLLAMA_IMAGE_DESCRIPTION_MODEL=moondream
OLLAMA_IMAGE_EMBEDDING_MODEL=mxbai-embed-large
OLLAMA_VISION_MODEL=moondream
# CHROMA_DB_DIR=       # defaults to ~/chroma_multimodal
```

### 5. Start Ollama

```bash
# In a dedicated terminal — keep it running
ollama serve
```

### 6. Pull required models

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
ollama pull mxbai-embed-large
ollama pull moondream
```

Or use the Makefile shortcut:

```bash
make models
```

### 7. Build the vector index

Run notebooks 01–03 to populate the ChromaDB collections. This is a one-time operation:

```bash
make nb01
make nb02
make nb03
```

> ⚠️ Notebook 03 requires recipe images in `synthetic_recipe_images/`. Generating or downloading these is covered in notebook 02.

### 8. Launch the application

```bash
make app
# or
python app.py
```

Navigate to `http://127.0.0.1:7860` in your browser.

---

## Makefile Reference

```bash
# Setup
make install          # Install all Python dependencies
make models           # Pull all required Ollama models

# Run
make app              # Launch the Gradio web UI
make server           # Start the MCP server standalone
make client           # Run all MCP client demo calls
make verify           # Run MCP connection verification only

# Code quality
make lint             # Run flake8 across all source modules
make format           # Auto-format with black + isort
make test             # Run the full test suite
make test-unit        # Unit tests only (no Ollama required)
make test-integration # Integration / workflow tests

# Notebooks (must run in order)
make nb01             # Restaurant data preprocessing
make nb02             # Reviews & recipes preprocessing
make nb03             # Build multimodal vector index  ← required before retrieval tools work
make nb04             # Retrieval + metadata filter validation
make nb05             # Multimodal fusion tuning
make nb06             # Agent design validation
make nb07             # Multi-agent workflow validation
make nb08             # Chatbot interface prototype
make run-all-nb       # Execute all 8 notebooks sequentially

# Maintenance
make clean            # Remove Python build artefacts
make clean-db         # Delete the Chroma vector database (~/chroma_multimodal)
```

---

## Testing

The test suite covers all production modules with mocked LLM and ChromaDB calls, so tests run without Ollama.

```bash
# Run all 66 unit tests
make test-unit

# Run with verbose output
python -m pytest tests/ -v --tb=short
```

### Test coverage by module

| Test file | Covers | Tests |
|---|---|---|
| `test_json_utils.py` | `extract_json_text`, `parse_json_with_repair`, `safe_parse_*`, repair retries, `JSONRepairError` | 15 |
| `test_agents.py` | `AGENT_CONFIGS`, `TASK_CONFIGS`, `AGENT_PROMPTS`, `call_agent`, `call_json_agent` | 12 |
| `test_retrieval.py` | `unwrap_chroma`, `_minmax`, `fuse_rank` weight tuning, empty result handling | 13 |
| `test_chatbot.py` | `classify_intent`, `extract_preferences`, `build_workflow_input`, `format_recommendations`, static messages | 15 |
| `test_workflow.py` | All 6 node functions, `run_workflow` phase ordering, state immutability | 11 |

---

## Future Improvements

| Area | Improvement |
|---|---|
| **Retrieval** | Replace agent-simulated retrieval (Phase 2) with direct Chroma calls using the actual user profile as the query vector |
| **Database writes** | Implement the `add_restaurant` and `add_recipe` Gradio tab handlers to embed and upsert into Chroma |
| **Streaming** | Stream agent outputs token-by-token to the Gradio UI using `ChatOllama`'s async streaming API |
| **Caching** | Cache user profiles and retrieval results with a short TTL to reduce redundant LLM calls on repeat queries |
| **Evaluation** | Add an offline evaluation harness using a fixed test set of user profiles with ground-truth preference matches |
| **Model flexibility** | Abstract the LLM layer further to support swapping between Ollama, OpenAI-compatible, and Anthropic endpoints via a single config flag |
| **Metadata enrichment** | Enrich the vector index with structured tags (price tier, vibe tags, allergen flags) to enable richer compound filters |
| **Auth & multi-user** | Add session management to the Gradio UI so each user maintains a separate preference profile and history |
| **Observability** | Integrate structured logging (JSON log lines per agent call) and a simple dashboard for monitoring workflow latency per phase |
| **Docker** | Add a `Dockerfile` and `docker-compose.yml` targeting Python 3.11 for fully reproducible deployment |

---

## Author

**Kunal Kiran Sutar**
GitHub: [@kunalksutar](https://github.com/kunalksutar)

---

*Built as a demonstration of production-grade AI systems engineering: multi-agent orchestration, multimodal RAG, MCP tool exposure, and local LLM inference — fully offline, fully modular, fully tested.*

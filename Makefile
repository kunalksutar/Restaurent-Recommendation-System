# ============================================================
# Connoisseur Companion — Makefile
# ============================================================
# Usage: make <target>
# PRE-REQUISITE: Ollama must be running (ollama serve)

.PHONY: help install models app server client verify \
        lint format test test-unit test-integration \
        nb01 nb02 nb03 nb04 nb05 nb06 nb07 nb08 run-all-nb \
        clean clean-db

PYTHON    := python
PIP       := pip
NB_DIR    := NewNotebooks
NBCONVERT := jupyter nbconvert --to notebook --execute --inplace

# ── Default ──────────────────────────────────────────────────────────────────

help:
	@echo "============================================================"
	@echo "  Connoisseur Companion"
	@echo "============================================================"
	@echo ""
	@echo "SETUP"
	@echo "  make install        Install all dependencies"
	@echo "  make models         Pull required Ollama models"
	@echo ""
	@echo "RUN"
	@echo "  make app            Launch the Gradio app (app.py)"
	@echo "  make server         Start the MCP server (server.py)"
	@echo "  make client         Run the MCP client demos (client.py)"
	@echo "  make verify         Run MCP connection verification only"
	@echo ""
	@echo "CODE QUALITY"
	@echo "  make lint           Run flake8 across all source modules"
	@echo "  make format         Auto-format with black + isort"
	@echo "  make test           Run the full test suite"
	@echo "  make test-unit      Run only unit tests (fast, no Ollama needed)"
	@echo "  make test-integration  Run integration tests (Ollama must be running)"
	@echo ""
	@echo "NOTEBOOKS  (must run in order 01 → 08)"
	@echo "  make nb01 ... nb08  Execute a single notebook"
	@echo "  make run-all-nb     Execute all notebooks sequentially"
	@echo ""
	@echo "MAINTENANCE"
	@echo "  make clean          Remove Python build artefacts"
	@echo "  make clean-db       Remove persisted Chroma vector database"

# ── Setup ─────────────────────────────────────────────────────────────────────

install:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "Dependencies installed."

models:
	@echo "Pulling Ollama models..."
	ollama pull llama3.2:3b
	ollama pull nomic-embed-text
	ollama pull mxbai-embed-large
	ollama pull moondream
	@echo "All models pulled."

# ── Run ───────────────────────────────────────────────────────────────────────

app:
	$(PYTHON) app.py

server:
	$(PYTHON) server.py

client:
	$(PYTHON) client.py

verify:
	$(PYTHON) client.py --verify-only

# ── Code quality ──────────────────────────────────────────────────────────────

lint:
	flake8 utils/ agents/ retrieval/ workflow/ chatbot/ tests/ app.py server.py client.py \
	  --max-line-length=100 --extend-ignore=E501

format:
	black utils/ agents/ retrieval/ workflow/ chatbot/ tests/ app.py server.py client.py \
	  --line-length=100
	isort utils/ agents/ retrieval/ workflow/ chatbot/ tests/ app.py server.py client.py \
	  --profile black

# ── Tests ─────────────────────────────────────────────────────────────────────

test:
	pytest tests/ -v --tb=short

test-unit:
	pytest tests/test_json_utils.py tests/test_agents.py \
	       tests/test_retrieval.py  tests/test_chatbot.py \
	  -v --tb=short

test-integration:
	pytest tests/test_workflow.py -v --tb=short

# ── Notebooks ─────────────────────────────────────────────────────────────────

nb01:
	$(NBCONVERT) $(NB_DIR)/01_restaurant_data_preprocessing.ipynb

nb02:
	$(NBCONVERT) $(NB_DIR)/02_reviews_recipes_preprocessing.ipynb

nb03:
	$(NBCONVERT) $(NB_DIR)/03_construct_multimodal_vector_index.ipynb

nb04:
	$(NBCONVERT) $(NB_DIR)/04_retrieval_metadata_filtering.ipynb

nb05:
	$(NBCONVERT) $(NB_DIR)/05_multimodal_similarity_fusion.ipynb

nb06:
	$(NBCONVERT) $(NB_DIR)/06_designing_agents.ipynb

nb07:
	$(NBCONVERT) $(NB_DIR)/07_multi_agent_workflow.ipynb

nb08:
	$(NBCONVERT) $(NB_DIR)/08_chatbot_interface.ipynb

run-all-nb: nb01 nb02 nb03 nb04 nb05 nb06 nb07 nb08
	@echo "All notebooks executed successfully."

# ── Maintenance ───────────────────────────────────────────────────────────────

clean:
	find . -type f -name "*.pyc"    -not -path "./.git/*" -delete 2>/dev/null || true
	find . -type d -name "__pycache__" -not -path "./.git/*" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.egg-info" -type d  -exec rm -rf {} + 2>/dev/null || true
	find . -name ".pytest_cache" -type d -exec rm -rf {} + 2>/dev/null || true
	@echo "Build artefacts cleaned."

clean-db:
	rm -rf ~/chroma_multimodal
	@echo "Chroma vector database removed."

# ============================================================
# Restaurant Recommendation System — Makefile
# ============================================================
# Provides CI targets for setup, quality checks, and notebook execution.

.PHONY: help install install-dev lint format test clean clean-db \
        nb01 nb02 nb03 nb04 nb05 nb06 nb07 nb08 run-all-nb

PYTHON    := python
PIP       := pip
NB_DIR    := NewNotebooks
NBCONVERT := jupyter nbconvert --to notebook --execute --inplace

# ---- Default target ----
help:
	@echo "============================================================"
	@echo "  Restaurant Recommendation System"
	@echo "============================================================"
	@echo ""
	@echo "SETUP"
	@echo "  make install        Install production dependencies"
	@echo "  make install-dev    Install all deps (prod + dev tools)"
	@echo ""
	@echo "CODE QUALITY"
	@echo "  make lint           Run flake8 linter"
	@echo "  make format         Format code with black + isort"
	@echo "  make test           Run pytest suite"
	@echo ""
	@echo "NOTEBOOKS  (must run in order 01 → 08)"
	@echo "  make nb01           Restaurant data preprocessing"
	@echo "  make nb02           Reviews & recipes preprocessing"
	@echo "  make nb03           Build multimodal vector index"
	@echo "  make nb04           Test retrieval with metadata filters"
	@echo "  make nb05           Multimodal similarity fusion"
	@echo "  make nb06           Design specialized agents"
	@echo "  make nb07           Multi-agent workflow"
	@echo "  make nb08           Chatbot interface"
	@echo "  make run-all-nb     Execute all notebooks sequentially"
	@echo ""
	@echo "MAINTENANCE"
	@echo "  make clean          Remove Python build artifacts"
	@echo "  make clean-db       Remove persisted Chroma vector DB"
	@echo ""
	@echo "PRE-REQUISITE: Ollama must be running (ollama serve)"

# ---- Setup ----
install:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

install-dev:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install black isort flake8 pytest

# ---- Code quality ----
lint:
	flake8 $(NB_DIR)/ --max-line-length=100 --extend-exclude="*.ipynb"

format:
	black $(NB_DIR)/ --line-length=100
	isort $(NB_DIR)/ --profile black

test:
	pytest tests/ -v --tb=short

# ---- Notebooks ----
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

# ---- Maintenance ----
clean:
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.egg-info" -type d -exec rm -rf {} + 2>/dev/null || true
	find . -name ".pytest_cache" -type d -exec rm -rf {} + 2>/dev/null || true
	@echo "Build artifacts cleaned."

clean-db:
	rm -rf ~/chroma_multimodal
	@echo "Chroma vector database removed."

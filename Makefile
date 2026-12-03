.PHONY: setup parse-eloranta scan-ore-index scan-ore-transcribe align-puquina export-cldf validate-sqlite build-hf kv-prefix test lint clean

PYTHON ?= python
VENV ?= .venv
ifeq ($(OS),Windows_NT)
	VENV_BIN := $(VENV)/Scripts
else
	VENV_BIN := $(VENV)/bin
endif

setup:
	$(PYTHON) -m venv $(VENV)
	$(VENV_BIN)/pip install --upgrade pip
	$(VENV_BIN)/pip install -e ".[dev,linguistics]"

parse-eloranta:
	$(VENV_BIN)/python -m src.extract.parse_eloranta_grammar

scan-ore-index:
	$(VENV_BIN)/python -m src.extract.ingest_raw scan-ore --mode index

scan-ore-transcribe:
	$(VENV_BIN)/python -m src.extract.ingest_raw scan-ore --mode transcribe

align-puquina:
	$(VENV_BIN)/python -m src.dataset.align_puquina_parallel

export-cldf:
	$(VENV_BIN)/python -m src.dataset.export_cldf

validate-sqlite:
	$(VENV_BIN)/python -m src.dataset.validate_and_sqlite

build-hf:
	$(VENV_BIN)/python -m src.dataset.build_hf_dataset

kv-prefix:
	$(VENV_BIN)/python -m src.inference.kv_grammar_engine

test:
	$(VENV_BIN)/pytest

lint:
	$(VENV_BIN)/ruff check src tests
	$(VENV_BIN)/mypy src tests

clean:
	rm -rf data/interim/*.jsonl data/processed/*.parquet data/processed/*.jsonl .pytest_cache .mypy_cache .ruff_cache

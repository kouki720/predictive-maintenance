
.PHONY: help all install test pipeline prefect-flow dvc-pipeline clean

PYTHON = python

help:
	@echo Available commands:
	@echo make all
	@echo make install
	@echo make test
	@echo make pipeline
	@echo make prefect-flow
	@echo make dvc-pipeline
	@echo make clean

# Complete project workflow
all: install test pipeline
	@echo Project workflow completed successfully.

# Install project dependencies
install:
	$(PYTHON) -m pip install -r requirements.txt

# Run all Pytest tests
test:
	$(PYTHON) -m pytest -v

# Main pipeline through Prefect
pipeline: prefect-flow

prefect-flow:
	$(PYTHON) -m src.orchestration.prefect_flow

# Run DVC directly, bypassing Prefect
dvc-pipeline:
	dvc repro

# Clean temporary files
clean:
	@echo Clean target not configured yet.

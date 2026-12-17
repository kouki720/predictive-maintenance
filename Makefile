
.PHONY: help all install test pipeline clean

PYTHON = python

help:
	@echo Available commands:
	@echo make all
	@echo make install
	@echo make test
	@echo make pipeline
	@echo make clean

# Complete project workflow
all: install test pipeline
	@echo Project workflow completed successfully.

# Install dependencies
install:
	$(PYTHON) -m pip install -r requirements.txt

# Run all tests
test:
	$(PYTHON) -m pytest -v

# Execute DVC pipeline
pipeline:
	dvc repro

# Clean temporary files
clean:
	@echo Clean target not configured yet.

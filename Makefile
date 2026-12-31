PYTHON ?= python
VENV ?= .venv
VENV_PYTHON ?= $(VENV)/bin/python
STREAMLIT ?= $(VENV)/bin/streamlit

.PHONY: help install test mock viewer compile check clean

help:
	@echo "Targets:"
	@echo "  install  Install package and dev dependencies into current Python"
	@echo "  test     Run offline pytest suite"
	@echo "  mock     Run 30-item offline mock benchmark into artifacts/local-mock"
	@echo "  viewer   Launch Streamlit trace viewer on http://localhost:8501"
	@echo "  compile  Byte-compile Python sources to verify syntax"
	@echo "  check    Run compile, test, and mock smoke check"
	@echo "  clean    Remove temporary mock output and Python caches"

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

mock:
	$(PYTHON) run_benchmark.py --mock --limit 30 --output artifacts/local-mock

viewer:
	streamlit run app/trace_viewer.py --server.port 8501

compile:
	$(PYTHON) -m compileall -q src app tests run_benchmark.py

check: compile test mock

clean:
	rm -rf artifacts/local-mock .pytest_cache
	find . -type d -name __pycache__ -exec rm -rf {} +

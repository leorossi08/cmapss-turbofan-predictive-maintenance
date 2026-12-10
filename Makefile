# Shortcuts for the common tasks. `make help` lists the targets.
PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: help install test run

help:        ## list the targets
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*## /\t/'

install:     ## install the package and pytest in editable mode
	$(PY) -m pip install -e ".[dev]"

test:        ## run the test suite
	$(PY) -m pytest

run:         ## run the final method on one subset: make run SUBSET=FD004
	$(PY) -m pdm_cmaps --subset $(or $(SUBSET),FD004)

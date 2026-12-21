# Shortcuts for the common tasks. `make help` lists the targets.
PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: help install test run benchmark

help:        ## list the targets
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*## /\t/'

install:     ## install the package and pytest in editable mode
	$(PY) -m pip install -e ".[dev]"

test:        ## run the test suite
	$(PY) -m pytest

run:         ## run the final method on one subset: make run SUBSET=FD004
	$(PY) -m pdm_cmapss --steps monitoring --subsets $(or $(SUBSET),FD004)

benchmark:   ## RUL benchmark with the chosen hyperparameters (needs .[benchmark]): make benchmark SUBSET=FD004
	$(PY) -m pdm_cmapss.experiments.rul.official_benchmark --part tuned --subsets $(or $(SUBSET),FD004) --output-dir results/benchmark_oficial_tuned

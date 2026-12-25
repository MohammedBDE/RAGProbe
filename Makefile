.PHONY: install format lint test demo dashboard baseline

install:
	pip install -e ".[dashboard,dev]"

format:
	black src tests examples
	ruff check --fix src tests examples

lint:
	black --check src tests examples
	ruff check src tests examples

test:
	pytest -n auto

demo:
	ragprobe run --target configs/demo.yaml --no-judge

dashboard:
	ragprobe dashboard

# Accept the demo app's current behaviour as the reference for the CI gate.
baseline:
	ragprobe run --target configs/demo.yaml --no-judge --export baselines/demo.json

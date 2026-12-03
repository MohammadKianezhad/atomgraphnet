.PHONY: install test clean

install:
	pip install -e ".[test]"

test:
	pytest -q

clean:
	rm -rf build dist *.egg-info .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

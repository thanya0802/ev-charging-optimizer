DATA ?= data/sessions.csv

test:
	python3 -m pytest -q

lint:
	ruff check .

run:
	python3 -m evopt.cli --data $(DATA) --out results

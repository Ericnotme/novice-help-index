PYTHON ?= python3
OUT ?= build/demo

.PHONY: demo test
demo:
	$(PYTHON) make_demo.py --out "$(OUT)"
	$(PYTHON) index_pipeline.py --config config/demo.json --posts "$(OUT)/posts.csv" --coverage "$(OUT)/coverage.csv" --out "$(OUT)/index.csv"
	$(PYTHON) event_study.py --index "$(OUT)/index.csv" --prices "$(OUT)/prices.csv" --calendar "$(OUT)/calendar.csv" --out "$(OUT)/study"
	$(PYTHON) confirm.py --index "$(OUT)/index.csv" --prices "$(OUT)/prices.csv" --friction "$(OUT)/friction.csv" --instruments "$(OUT)/instruments.csv" --out "$(OUT)/confirmation.csv"
	$(PYTHON) overlay.py --confirmation "$(OUT)/confirmation.csv" --prices "$(OUT)/prices.csv" --asset DEMO_A --benchmark DEMO_F --test-start 2025-02-10 --out "$(OUT)/risk"

test:
	$(PYTHON) -m unittest discover -s tests -v

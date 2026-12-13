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
	$(PYTHON) -m unittest tests.test_confirmation tests.test_demo tests.test_index tests.test_overlay tests.test_prepare tests.test_study -v

# v2 requires the separate research dependencies; v1 demo/test remains compatible.
V2_STATUS_OUT ?= build/v2-status
.PHONY: test-v2 v2-status
test-v2:
	$(PYTHON) -m unittest discover -s tests -v

# Source status deliberately does NOT use synthetic or third-party proxy data.
v2-status:
	$(PYTHON) v2_dataset.py --config config/protocol-v2.json --manifest config/data-source-check-2026-12-10.json --out "$(V2_STATUS_OUT)"
	$(PYTHON) evaluate_incremental.py --panel "$(V2_STATUS_OUT)/panel.csv" --audit "$(V2_STATUS_OUT)/audit.json" --out-dir "$(V2_STATUS_OUT)/evaluation"

.PHONY: test-v3 v3-coverage
test-v3:
	OPENBLAS_NUM_THREADS=1 $(PYTHON) -m unittest discover -s tests
	$(PYTHON) experiments/money_proxy/test_money_proxy.py
v3-coverage:
	$(PYTHON) tools/prospective_review.py

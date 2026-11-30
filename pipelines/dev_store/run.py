#!/usr/bin/env python3
"""Run the benchmark's pipeline on a DEVELOPMENT store.  [offline]

A development store is a store made by ``hnav/labeling/genset`` with a seed that
is not one of the registered seeds. Results go to ``pipelines/dev_store/results/
<store>_seed<seed>/<model>_<date>/`` and are stamped as development data; they
are not campaign results and are not the registered test set. A registered store
is refused here.

    python pipelines/dev_store/run.py pages --store-dir DIR
    python pipelines/dev_store/run.py run   --store-dir DIR --llm-model NAME --dry-run
    python pipelines/dev_store/run.py run   --store-dir DIR --llm-model NAME

Commands, order and checks: ``pipelines/DEV_STORE_RUNBOOK.md``. The engine is
``pipelines/_shared/custom_store.py``.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pipelines._shared.custom_store import main  # noqa: E402

DATA_CLASS = "development"
RESULTS = pathlib.Path(__file__).resolve().parent / "results"

if __name__ == "__main__":
    raise SystemExit(main(DATA_CLASS, RESULTS))

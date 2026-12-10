# Rama V2 project map

- `main.py` — root orchestrator and Streamlit human-evaluation GUI.
- `rama/pipeline.py` — candidate generation, scoring, retries, fallback.
- `rama/ranker.py` — semantic/novelty scoring plus optional learned regression ranker.
- `rama/feedback_store.py` — append-only human ratings in TSV.
- `data/feedback.tsv` — created by the GUI when the first rating is saved (git-ignored).
- `examples/feedback_examples.tsv` — tiny TSV schema illustration only.
- `scripts/train_ranker.py` — train a continuous score model from human feedback TSV.
- `tests/` — unit tests.

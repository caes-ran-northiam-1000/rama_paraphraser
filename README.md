# Rama Paraphraser V2

Rama V2 adds a human-in-the-loop evaluation interface and a continuous 0.00–1.00 feedback dataset. The root `main.py` is the project orchestrator: it launches the GUI by default and routes CLI commands when requested.

## What changed in V2

- **TSV only:** training examples and human feedback use tab-separated `.tsv` files. There are no CSV datasets or CSV training options.
- **Root orchestrator:** `main.py` launches the graphical interface (`python main.py` or `python main.py gui`) and forwards `paraphrase` / `info` commands to the CLI.
- **Human evaluation GUI:** enter source text, generate candidates, inspect attempts, edit a candidate, view model scoring, and provide a human score plus written feedback.
- **Exact 0–1 scale:** `0.00 = 0/100`; `1.00 = 100/100`. The slider moves in 0.01 increments.
- **Append-only feedback:** saved records go to `data/feedback.tsv` by default, with source text, candidate, score, comments, timestamp, and origin.
- **Continuous ranker training:** the training script learns a regression score from human ratings, instead of binary labels.
- **No silent retraining:** saving a rating only adds a TSV record. Model weights change only when you explicitly run the training script.

## Installation

Python 3.10+:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[gui,train,dev]"
cp .env.example .env
```

## Launch the GUI

```bash
python main.py
# or
python main.py gui
# direct Streamlit launch
streamlit run main.py
```

The first launch downloads the configured Hugging Face models. CPU works but may be slow; CUDA is selected automatically when available.

## GUI workflow

1. Paste the original text.
2. Select the automatic acceptance threshold and attempt limit in the sidebar.
3. Click **Generate paraphrase**.
4. Compare candidate attempts and select one for review.
5. Edit the candidate if you want to evaluate a corrected version.
6. Review Rama's model score and component scores.
7. Set your human score from 0.00 to 1.00 and enter correction notes.
8. Save. The row is appended to `data/feedback.tsv`.

Your human score is the ground-truth feedback label. It is intentionally kept separate from the automatic model score. A high model score does not override a low human rating.

## Train the human-feedback ranker

Collect at least 10 ratings before the script will run; a meaningful model needs substantially more diverse, balanced, carefully reviewed examples. The bundled TSV is a schema demonstration, not a training corpus.

```bash
python scripts/train_ranker.py \
  --tsv data/feedback.tsv \
  --base-model cross-encoder/ms-marco-MiniLM-L-6-v2 \
  --output-dir models/rama-ranker-v2 \
  --epochs 3
```

Then set this in `.env` and restart the app:

```dotenv
RAMA_RANKER_MODEL=models/rama-ranker-v2
```

The learned scalar is passed through a sigmoid and blended with the transparent semantic/novelty score. Validate the trained ranker on held-out human ratings before relying on it. Do not interpret an unvalidated score as a statistically calibrated probability.

## CLI

```bash
python main.py paraphrase "Machine learning algorithms learn patterns from data."
python main.py paraphrase "Your text" --json
python main.py info
```

## Optional API

```bash
pip install -e ".[api]"
uvicorn rama.api:app --host 127.0.0.1 --port 8000
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `RAMA_GENERATOR_MODEL` | `Vamsi/T5_Paraphrase_Paws` | Seq2seq generator |
| `RAMA_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Semantic similarity |
| `RAMA_RANKER_MODEL` | empty | Optional human-feedback-trained regression ranker |
| `RAMA_DEVICE` | `auto` | `auto`, `cpu`, or `cuda` |
| `RAMA_SCORE_THRESHOLD` | `0.80` | Automatic candidate acceptance threshold |
| `RAMA_MAX_RETRIES` | `2` | Total generation attempts |
| `RAMA_FEEDBACK_FILE` | `data/feedback.tsv` | Human feedback destination |

## Tests

```bash
pytest
```

Tests use mock models and do not download transformer weights. Actual inference and fine-tuning require model downloads and have not been executed as part of packaging.

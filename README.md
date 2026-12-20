# Rama Paraphraser V2

Rama V2 adds a human-in-the-loop evaluation interface and a continuous 0.00–1.00 feedback dataset. The root `main.py` is the project orchestrator: it launches the GUI by default and routes CLI commands when requested.

## Table of Contents

- [Overview](#overview)
- [What Changed in V2](#what-changed-in-v2)
- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [GUI Workflow](#gui-workflow)
- [Training the Ranker](#training-the-ranker)
- [CLI Reference](#cli-reference)
- [API](#api)
- [Configuration](#configuration)
- [Data Format](#data-format)
- [Testing](#testing)
- [Architecture](#architecture)

## Overview

Rama Paraphraser is a text paraphrasing tool with human-in-the-loop evaluation. It generates paraphrases using transformer models and allows users to provide feedback to train a custom ranking model.

### Key Capabilities

- **Paraphrase generation**: Generate multiple paraphrase candidates
- **Human evaluation**: Rate paraphrases on a 0.00–1.00 scale
- **Feedback collection**: Continuous feedback dataset
- **Custom ranker training**: Train a regression model from human ratings
- **CLI and GUI**: Both command-line and graphical interfaces
- **Optional API**: REST API for integration

## What Changed in V2

### TSV Only

- Training examples and human feedback use tab-separated `.tsv` files
- No CSV datasets or CSV training options

### Root Orchestrator

- `main.py` launches the graphical interface (`python main.py` or `python main.py gui`)
- Forwards `paraphrase` / `info` commands to the CLI

### Human Evaluation GUI

- Enter source text
- Generate candidates
- Inspect attempts
- Edit a candidate
- View model scoring
- Provide human score (0.00–1.00) and written feedback

### Exact 0–1 Scale

- `0.00 = 0/100`
- `1.00 = 100/100`
- Slider moves in 0.01 increments

### Append-Only Feedback

- Saved records go to `data/feedback.tsv` by default
- Includes: source text, candidate, score, comments, timestamp, origin

### Continuous Ranker Training

- Training script learns a regression score from human ratings
- Instead of binary labels

### No Silent Retraining

- Saving a rating only adds a TSV record
- Model weights change only when you explicitly run the training script

## Features

### Paraphrase Generation

- **Multiple candidates**: Generate multiple paraphrase attempts
- **Configurable threshold**: Set automatic acceptance threshold
- **Attempt limit**: Control maximum generation attempts
- **Model scoring**: Automatic model scoring of candidates

### Human Evaluation

- **Interactive GUI**: Streamlit-based evaluation interface
- **Candidate editing**: Edit candidates before rating
- **Component scores**: View model component scores
- **Human scoring**: Provide 0.00–1.00 rating
- **Written feedback**: Add comments and corrections

### Feedback Dataset

- **Append-only**: All ratings preserved
- **Rich metadata**: Source, candidate, score, comments, timestamp, origin
- **TSV format**: Easy to process and analyze

### Custom Ranker Training

- **Regression model**: Learn from human ratings
- **Cross-encoder**: Uses cross-encoder architecture
- **Validation**: Validate on held-out ratings
- **Continuous improvement**: Retrain as more data collected

### CLI

- **Paraphrase command**: Generate paraphrases from command line
- **JSON output**: Machine-readable output option
- **Info command**: View system information

### Optional API

- **REST API**: FastAPI-based API server
- **Paraphrase endpoint**: Generate paraphrases via HTTP
- **Configurable**: Customizable host and port

## Prerequisites

- **Python**: 3.10 or higher
- **GPU**: Optional (CUDA selected automatically when available)
- **Hugging Face Access**: For downloading models (first launch)

## Installation

### Step 1: Clone Repository

```bash
git clone <repository-url>
cd rama_paraphraser
```

### Step 2: Create Virtual Environment

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
pip install -e ".[gui,train,dev]"
```

### Step 4: Configure Environment

```bash
cp .env.example .env
# Edit .env with your settings
```

## Quick Start

### Launch GUI

```bash
python main.py
# or
python main.py gui
# or direct Streamlit launch
streamlit run main.py
```

The first launch downloads the configured Hugging Face models. CPU works but may be slow; CUDA is selected automatically when available.

### CLI Paraphrase

```bash
python main.py paraphrase "Machine learning algorithms learn patterns from data."
```

### View Info

```bash
python main.py info
```

## GUI Workflow

### Step 1: Enter Source Text

Paste the original text you want to paraphrase into the source text area.

### Step 2: Configure Settings

In the sidebar, select:
- **Automatic acceptance threshold**: Score threshold for auto-accept
- **Attempt limit**: Maximum number of generation attempts

### Step 3: Generate Paraphrase

Click **Generate paraphrase** to generate candidate paraphrases.

### Step 4: Review Candidates

Compare the generated candidate attempts and select one for detailed review.

### Step 5: Edit (Optional)

Edit the selected candidate if you want to evaluate a corrected version.

### Step 6: Review Model Scores

Review Rama's model score and component scores (semantic similarity, novelty, etc.).

### Step 7: Provide Human Rating

Set your human score from 0.00 to 1.00 using the slider and enter correction notes in the comments field.

### Step 8: Save

Click Save to append the rating to `data/feedback.tsv`.

### Important Notes

- Your human score is the ground-truth feedback label
- It is intentionally kept separate from the automatic model score
- A high model score does not override a low human rating
- Collect diverse, balanced, carefully reviewed examples for meaningful training

## Training the Ranker

### Data Requirements

Collect at least 10 ratings before the script will run. A meaningful model needs substantially more:
- Diverse examples
- Balanced ratings across the 0.00–1.00 range
- Carefully reviewed examples

The bundled TSV is a schema demonstration, not a training corpus.

### Training Command

```bash
python scripts/train_ranker.py \
  --tsv data/feedback.tsv \
  --base-model cross-encoder/ms-marco-MiniLM-L-6-v2 \
  --output-dir models/rama-ranker-v2 \
  --epochs 3
```

### Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--tsv` | Path to feedback TSV file | `data/feedback.tsv` |
| `--base-model` | Base cross-encoder model | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `--output-dir` | Output directory for trained model | `models/rama-ranker-v2` |
| `--epochs` | Number of training epochs | `3` |
| `--batch-size` | Training batch size | `16` |
| `--learning-rate` | Learning rate | `2e-5` |
| `--warmup-steps` | Warmup steps | `0` |

### Configure Trained Model

After training, set this in `.env` and restart the app:

```dotenv
RAMA_RANKER_MODEL=models/rama-ranker-v2
```

### Model Behavior

The learned scalar is passed through a sigmoid and blended with the transparent semantic/novelty score.

### Validation

Validate the trained ranker on held-out human ratings before relying on it. Do not interpret an unvalidated score as a statistically calibrated probability.

## CLI Reference

### Paraphrase Command

```bash
python main.py paraphrase "Your text here"
```

#### Options

| Option | Description |
|--------|-------------|
| `--json` | Output as JSON |
| `--threshold` | Acceptance threshold |
| `--max-retries` | Maximum generation attempts |

### Info Command

```bash
python main.py info
```

Displays system information including:
- Model versions
- Configuration
- Data statistics

### GUI Command

```bash
python main.py gui
```

Launches the Streamlit GUI.

## API

### Installation

```bash
pip install -e ".[api]"
```

### Start Server

```bash
uvicorn rama.api:app --host 127.0.0.1 --port 8000
```

### API Endpoints

#### POST /paraphrase

Generate a paraphrase.

**Request:**

```json
{
  "text": "Original text to paraphrase",
  "threshold": 0.8,
  "max_retries": 2
}
```

**Response:**

```json
{
  "original": "Original text",
  "paraphrase": "Paraphrased text",
  "score": 0.85,
  "attempts": 2
}
```

#### GET /info

Get system information.

## Configuration

### Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `RAMA_GENERATOR_MODEL` | `Vamsi/T5_Paraphrase_Paws` | Seq2seq generator |
| `RAMA_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Semantic similarity |
| `RAMA_RANKER_MODEL` | empty | Optional human-feedback-trained regression ranker |
| `RAMA_DEVICE` | `auto` | `auto`, `cpu`, or `cuda` |
| `RAMA_SCORE_THRESHOLD` | `0.80` | Automatic candidate acceptance threshold |
| `RAMA_MAX_RETRIES` | `2` | Total generation attempts |
| `RAMA_FEEDBACK_FILE` | `data/feedback.tsv` | Human feedback destination |

### .env File

```dotenv
# Models
RAMA_GENERATOR_MODEL=Vamsi/T5_Paraphrase_Paws
RAMA_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RAMA_RANKER_MODEL=models/rama-ranker-v2

# Device
RAMA_DEVICE=auto

# Generation
RAMA_SCORE_THRESHOLD=0.80
RAMA_MAX_RETRIES=2

# Data
RAMA_FEEDBACK_FILE=data/feedback.tsv
```

## Data Format

### Feedback TSV Format

```tsv
source	candidate	score	comments	timestamp	origin
Original text here	Paraphrased text here	0.85	Good quality	2024-01-01T00:00:00Z	gui
```

### Fields

| Field | Description |
|-------|-------------|
| `source` | Original source text |
| `candidate` | Generated paraphrase |
| `score` | Human rating (0.00–1.00) |
| `comments` | Written feedback/comments |
| `timestamp` | ISO 8601 timestamp |
| `origin` | Origin of the rating (gui, cli, api) |

## Testing

### Run Tests

```bash
pytest
```

### Test Notes

- Tests use mock models
- Tests do not download transformer weights
- Actual inference and fine-tuning require model downloads
- Fine-tuning has not been executed as part of packaging

## Architecture

### Components

- **main.py**: Project orchestrator (GUI and CLI routing)
- **scripts/train_ranker.py**: Ranker training script
- **rama/**: Core library modules
- **rama/api/**: Optional API module

### Model Architecture

- **Generator**: T5-based seq2seq model for paraphrase generation
- **Embedding**: Sentence transformer for semantic similarity
- **Ranker**: Cross-encoder for human-feedback-based scoring (optional)

### Scoring

The final score is a blend of:
- Semantic similarity (from embedding model)
- Novelty (measure of difference from original)
- Human feedback ranker (if trained)

### Data Flow

1. User provides source text
2. Generator creates candidate paraphrases
3. Each candidate is scored (semantic + novelty)
4. If human-feedback ranker is available, its score is blended in
5. Best candidate above threshold is returned
6. User can provide feedback
7. Feedback is saved to TSV
8. Ranker can be retrained from accumulated feedback

## License

[Add license information here]

## Contributing

[Add contributing guidelines here]

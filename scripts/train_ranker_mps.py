#!/usr/bin/env python3

"""
Rama V2: frequency-weighted human-feedback regression trainer.

- Preserves every valid feedback row.
- Does NOT deduplicate repeated pairs.
- Random row-level 80/10/10 split.
- Dynamic batch padding.
- MPS/CUDA/CPU device selection.
- Gradient accumulation.
- Validation MAE early stopping.
- Held-out test evaluation.
"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(requested)

    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this PyTorch installation.")

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    return device


def load_data(path):
    print(f"Reading TSV: {path}")

    df = pd.read_csv(path, sep="\t", dtype=str)

    required = {"original", "paraphrase", "score"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    initial_rows = len(df)

    df["original"] = df["original"].fillna("").str.strip()
    df["paraphrase"] = df["paraphrase"].fillna("").str.strip()
    df["score"] = pd.to_numeric(df["score"], errors="coerce")

    # Remove malformed records and repeated header rows.
    df = df.dropna(subset=["score"])
    df = df[
        (df["original"] != "")
        & (df["paraphrase"] != "")
        & df["score"].between(0.0, 1.0)
    ].copy()

    df["score"] = df["score"].astype("float32")

    if len(df) < 30:
        raise ValueError("Not enough valid feedback rows.")

    print(f"Input rows: {initial_rows:,}")
    print(f"Valid training rows: {len(df):,}")
    print(f"Discarded rows: {initial_rows - len(df):,}")
    print(f"Unique pairs: {df[['original', 'paraphrase']].drop_duplicates().shape[0]:,}")
    print("Repeated pairs are intentionally preserved.")

    return df.reset_index(drop=True)


def split_data(df, seed):
    """
    Random row-level split.

    Repeated pairs may appear in multiple splits. This is intentional
    for the frequency-weighted pipeline experiment, but test metrics
    are NOT an unseen-pair generalization estimate.
    """

    # Stratify by rounded score when there are enough examples per bin.
    strata = df["score"].round(1)
    counts = strata.value_counts()

    stratify = strata if counts.min() >= 3 else None

    train_val, test = train_test_split(
        df,
        test_size=0.10,
        random_state=seed,
        stratify=stratify,
    )

    train_strata = train_val["score"].round(1)
    train_counts = train_strata.value_counts()
    train_stratify = (
        train_strata if train_counts.min() >= 3 else None
    )

    train, val = train_test_split(
        train_val,
        test_size=1.0 / 9.0,
        random_state=seed + 1,
        stratify=train_stratify,
    )

    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


class PairDataset(Dataset):
    def __init__(self, frame):
        self.originals = frame["original"].tolist()
        self.paraphrases = frame["paraphrase"].tolist()
        self.scores = frame["score"].tolist()

    def __len__(self):
        return len(self.scores)

    def __getitem__(self, index):
        return (
            self.originals[index],
            self.paraphrases[index],
            self.scores[index],
        )


class PairCollator:
    def __init__(self, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch):
        originals, paraphrases, scores = zip(*batch)

        encoded = self.tokenizer(
            list(originals),
            list(paraphrases),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        encoded["labels"] = torch.tensor(
            scores,
            dtype=torch.float32,
        )

        return encoded


def evaluate(model, loader, device):
    model.eval()

    predictions = []
    targets = []

    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").to(device)

            inputs = {
                key: value.to(device)
                for key, value in batch.items()
            }

            logits = model(**inputs).logits.squeeze(-1)

            predictions.extend(logits.float().cpu().numpy())
            targets.extend(labels.float().cpu().numpy())

    predictions = np.asarray(predictions)
    targets = np.asarray(targets)

    mae = np.mean(np.abs(predictions - targets))
    rmse = np.sqrt(np.mean((predictions - targets) ** 2))

    if (
        len(np.unique(predictions)) > 1
        and len(np.unique(targets)) > 1
    ):
        pearson = pearsonr(predictions, targets).statistic
        spearman = spearmanr(predictions, targets).statistic
    else:
        pearson = float("nan")
        spearman = float("nan")

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "pearson": float(pearson),
        "spearman": float(spearman),
    }


def train(args):
    seed_everything(args.seed)
    device = get_device(args.device)

    print("\nDevice:", device)
    if device.type == "mps":
        print("Apple Metal backend selected.")

    df = load_data(args.tsv)

    # Optional subset for smoke tests.
    if args.max_rows and len(df) > args.max_rows:
        df = df.sample(
            n=args.max_rows,
            random_state=args.seed,
        ).reset_index(drop=True)
        print(f"Smoke-test subset: {len(df):,} rows")

    train_df, val_df, test_df = split_data(df, args.seed)

    print("\nDataset split:")
    print(f"Train:      {len(train_df):,}")
    print(f"Validation: {len(val_df):,}")
    print(f"Test:       {len(test_df):,}")

    print("\nTraining score distribution:")
    print(train_df["score"].describe())

    print("\nLoading tokenizer:", args.base_model)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    print("Loading regression model:", args.base_model)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=1,
        problem_type="regression",
        ignore_mismatched_sizes=True,
    )

    model.to(device)

    collator = PairCollator(tokenizer, args.max_length)

    train_loader = DataLoader(
        PairDataset(train_df),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
        pin_memory=False,
    )

    val_loader = DataLoader(
        PairDataset(val_df),
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=False,
    )

    test_loader = DataLoader(
        PairDataset(test_df),
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    updates_per_epoch = math.ceil(
        len(train_loader) / args.grad_accum
    )

    total_steps = updates_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_val_mae = float("inf")
    best_epoch = 0
    patience_counter = 0

    print("\nStarting training...")
    print("Batch size:", args.batch_size)
    print("Gradient accumulation:", args.grad_accum)
    print("Effective batch size:", args.batch_size * args.grad_accum)
    print("Maximum length:", args.max_length)
    print("Epochs:", args.epochs)

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        pending_microbatches = 0

        for step, batch in enumerate(train_loader):
            labels = batch.pop("labels").to(device)

            inputs = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs = model(**inputs)
            predictions = outputs.logits.squeeze(-1)

            loss = F.mse_loss(
                predictions.float(),
                labels.float(),
            )

            (loss / args.grad_accum).backward()

            running_loss += loss.item()
            pending_microbatches += 1

            is_last_batch = (step + 1) == len(train_loader)
            should_update = (
                pending_microbatches == args.grad_accum
                or is_last_batch
            )

            if should_update:
                # Correct scaling for a final incomplete accumulation group.
                if pending_microbatches < args.grad_accum:
                    correction = args.grad_accum / pending_microbatches
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.mul_(correction)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                pending_microbatches = 0

            if (step + 1) % 500 == 0:
                print(
                    f"Epoch {epoch + 1}: "
                    f"{step + 1}/{len(train_loader)} batches"
                )

        train_loss = running_loss / len(train_loader)
        val_metrics = evaluate(model, val_loader, device)

        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print(f"Train loss: {train_loss:.6f}")
        print(f"Validation MAE: {val_metrics['mae']:.6f}")
        print(f"Validation RMSE: {val_metrics['rmse']:.6f}")
        print(f"Validation Pearson: {val_metrics['pearson']:.5f}")
        print(f"Validation Spearman: {val_metrics['spearman']:.5f}")

        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_epoch = epoch + 1
            patience_counter = 0

            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)

            print("Saved new best checkpoint.")
        else:
            patience_counter += 1
            print(f"No validation improvement: {patience_counter}")

        if patience_counter >= args.patience:
            print("Early stopping.")
            break

    print("\nReloading best checkpoint for final test evaluation.")

    del model

    model = AutoModelForSequenceClassification.from_pretrained(
        output_dir
    ).to(device)

    test_metrics = evaluate(model, test_loader, device)

    report = {
        "experiment": "frequency_weighted_regression",
        "base_model": args.base_model,
        "device": str(device),
        "valid_rows": len(df),
        "train_rows": len(train_df),
        "validation_rows": len(val_df),
        "test_rows": len(test_df),
        "unique_pairs": int(
            df[["original", "paraphrase"]]
            .drop_duplicates()
            .shape[0]
        ),
        "duplicate_policy": "preserve_all_rows",
        "split_policy": "random_row_split",
        "best_epoch": best_epoch,
        "best_validation_mae": best_val_mae,
        "test_metrics": test_metrics,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.grad_accum,
        "learning_rate": args.learning_rate,
    }

    with open(output_dir / "training_report.json", "w") as file:
        json.dump(report, file, indent=2, allow_nan=True)

    print("\nFinal test metrics:")
    print(json.dumps(test_metrics, indent=2, allow_nan=True))
    print("\nCheckpoint saved to:", output_dir.resolve())
    print("Report saved to:", output_dir / "training_report.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--tsv", default="feedback_experiment.tsv")
    parser.add_argument(
        "--base-model",
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    parser.add_argument(
        "--output-dir",
        default="models/rama-ranker-experiment",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Optional row limit for smoke tests; 0 means all rows.",
    )

    train(parser.parse_args())

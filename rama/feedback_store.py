from __future__ import annotations
import csv
from datetime import datetime, timezone
from pathlib import Path
FIELDS = ["original", "paraphrase", "score", "feedback", "timestamp_utc", "source"]
class FeedbackStore:
    """Append-only human feedback storage using tab-separated values."""
    def __init__(self, path: str | Path = "data/feedback.tsv"):
        self.path = Path(path)
    def save(self, original: str, paraphrase: str, score: float, feedback: str = "", source: str = "gui") -> Path:
        if not 0.0 <= float(score) <= 1.0: raise ValueError("Human score must be between 0 and 1.")
        if not original.strip() or not paraphrase.strip(): raise ValueError("Original and paraphrase must not be empty.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_header = not self.path.exists() or self.path.stat().st_size == 0
        with self.path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t", quoting=csv.QUOTE_MINIMAL)
            if needs_header: writer.writeheader()
            writer.writerow({"original": original, "paraphrase": paraphrase, "score": f"{float(score):.4f}", "feedback": feedback.strip(), "timestamp_utc": datetime.now(timezone.utc).isoformat(), "source": source})
        return self.path
    def count(self) -> int:
        if not self.path.exists(): return 0
        with self.path.open("r", encoding="utf-8", newline="") as handle: return max(0, sum(1 for _ in csv.DictReader(handle, delimiter="\t")))

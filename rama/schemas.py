from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ScoreBreakdown:
    semantic_similarity: float
    lexical_novelty: float
    composite_score: float
    classifier_score: float | None = None
    final_score: float = 0.0


@dataclass
class ParaphraseResult:
    status: str
    output: str
    score: float
    attempts_used: int
    candidate: str
    score_breakdown: ScoreBreakdown | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

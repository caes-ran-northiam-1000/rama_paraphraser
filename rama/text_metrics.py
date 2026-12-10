import re
from collections import Counter


_WORD_RE = re.compile(r"\b[\w']+\b", re.UNICODE)


def tokens(text: str) -> list[str]:
    return [t.lower() for t in _WORD_RE.findall(text)]


def rouge_l_f1(a: str, b: str) -> float:
    """Token-level ROUGE-L F1, implemented without external dependencies."""
    x, y = tokens(a), tokens(b)
    if not x or not y:
        return 0.0
    # Keep memory bounded for unusually long inputs.
    if len(x) > 2000 or len(y) > 2000:
        x, y = x[:2000], y[:2000]
    previous = [0] * (len(y) + 1)
    for token_a in x:
        current = [0]
        for j, token_b in enumerate(y, start=1):
            if token_a == token_b:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[-1]))
        previous = current
    lcs = previous[-1]
    precision = lcs / len(x)
    recall = lcs / len(y)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def lexical_novelty(original: str, candidate: str,
                    min_novelty: float = 0.10,
                    max_novelty: float = 0.85) -> float:
    """
    Score lexical change on a bounded scale.
    Zero novelty means a near-copy; very high novelty is capped to avoid
    rewarding arbitrary word replacement as if it were better paraphrasing.
    """
    if original.strip().casefold() == candidate.strip().casefold():
        return 0.0
    raw_novelty = 1.0 - rouge_l_f1(original, candidate)
    if raw_novelty < min_novelty:
        return max(0.0, raw_novelty / max(min_novelty, 1e-8))
    if raw_novelty <= max_novelty:
        return 1.0
    # Penalize excessive divergence rather than rewarding it.
    return max(0.0, 1.0 - (raw_novelty - max_novelty) / max(1.0 - max_novelty, 1e-8))


def normalized_weights(semantic_weight: float, novelty_weight: float) -> tuple[float, float]:
    total = semantic_weight + novelty_weight
    if total <= 0:
        raise ValueError("At least one scoring weight must be positive")
    return semantic_weight / total, novelty_weight / total

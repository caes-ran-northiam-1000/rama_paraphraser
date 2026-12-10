from __future__ import annotations


from .schemas import ScoreBreakdown
from .text_metrics import lexical_novelty, normalized_weights


class RamaRanker:
    """
    Evaluates semantic preservation and lexical change.
    An optional fine-tuned cross-encoder adds a learned acceptability signal.
    """

    def __init__(self, embedding_model: str, device: str = "auto",
                 classifier_model: str | None = None,
                 semantic_weight: float = 0.70, novelty_weight: float = 0.30,
                 min_novelty: float = 0.10, max_novelty: float = 0.85):
        import torch
        import torch.nn.functional as F
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self._torch = torch
        self._functional = F
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.embedder = SentenceTransformer(embedding_model, device=device)
        self.classifier = None
        self.classifier_tokenizer = None
        if classifier_model:
            self.classifier_tokenizer = AutoTokenizer.from_pretrained(classifier_model)
            self.classifier = AutoModelForSequenceClassification.from_pretrained(
                classifier_model
            ).to(device)
            self.classifier.eval()
        self.semantic_weight, self.novelty_weight = normalized_weights(
            semantic_weight, novelty_weight
        )
        self.min_novelty = min_novelty
        self.max_novelty = max_novelty

    def _classifier_score(self, original: str, candidate: str) -> float | None:
        if self.classifier is None:
            return None
        batch = self.classifier_tokenizer(
            original, candidate, return_tensors="pt", truncation=True,
            max_length=512, padding=True
        ).to(self.device)
        with self._torch.inference_mode():
            logits = self.classifier(**batch).logits
            if logits.shape[-1] == 1:
                score = self._torch.sigmoid(logits).item()
            else:
                score = self._functional.softmax(logits, dim=-1)[0, -1].item()
        return float(score)

    def score(self, original: str, candidate: str) -> ScoreBreakdown:
        if not candidate.strip():
            return ScoreBreakdown(0.0, 0.0, 0.0, None, 0.0)
        if original.strip().casefold() == candidate.strip().casefold():
            return ScoreBreakdown(1.0, 0.0, 0.0, None, 0.0)

        embeddings = self.embedder.encode(
            [original, candidate], convert_to_tensor=True, normalize_embeddings=True
        )
        semantic = float(self._torch.sum(embeddings[0] * embeddings[1]).clamp(0, 1).item())
        novelty = lexical_novelty(
            original, candidate, self.min_novelty, self.max_novelty
        )
        composite = (
            self.semantic_weight * semantic + self.novelty_weight * novelty
        )
        classifier = self._classifier_score(original, candidate)
        # If a trained classifier exists, blend it as a learned signal.
        final = 0.80 * composite + 0.20 * classifier if classifier is not None else composite
        return ScoreBreakdown(
            semantic_similarity=semantic,
            lexical_novelty=novelty,
            composite_score=float(composite),
            classifier_score=classifier,
            final_score=float(final),
        )

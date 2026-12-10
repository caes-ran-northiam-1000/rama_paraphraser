from __future__ import annotations
from .config import RamaConfig
from .generator import RamaGenerator
from .ranker import RamaRanker
from .schemas import ParaphraseResult
class RamaParaphraserSystem:
    """Rama V2 generation, scoring, bounded retry, and original-text fallback."""
    def __init__(self, config: RamaConfig | None = None, generator=None, ranker=None):
        self.config = config or RamaConfig.from_env(); self.config.validate()
        self.generator = generator or RamaGenerator(self.config.generator_model, self.config.device, self.config.max_input_tokens, self.config.max_output_tokens)
        self.ranker = ranker or RamaRanker(embedding_model=self.config.embedding_model, device=self.config.device, classifier_model=self.config.ranker_model, semantic_weight=self.config.semantic_weight, novelty_weight=self.config.novelty_weight, min_novelty=self.config.min_novelty, max_novelty=self.config.max_novelty)
    def evaluate(self, original: str, candidate: str):
        if not original.strip() or not candidate.strip(): raise ValueError("Original and candidate text must not be empty.")
        return self.ranker.score(original, candidate)
    def generate_candidates(self, input_text: str) -> list[dict]:
        if not isinstance(input_text, str): raise TypeError("input_text must be a string")
        if not input_text.strip(): raise ValueError("input_text cannot be empty")
        if len(input_text) > self.config.max_input_chars: raise ValueError(f"Input exceeds the {self.config.max_input_chars}-character limit")
        history=[]
        for attempt in range(1,self.config.max_retries+1):
            candidate=self.generator.generate(input_text,attempt=attempt); breakdown=self.ranker.score(input_text,candidate)
            row={"attempt":attempt,"candidate":candidate,"score":breakdown.final_score,"semantic_similarity":breakdown.semantic_similarity,"lexical_novelty":breakdown.lexical_novelty,"classifier_score":breakdown.classifier_score,"score_breakdown":breakdown}; history.append(row)
            if breakdown.final_score >= self.config.score_threshold: break
        return history
    def process(self, input_text: str, verbose: bool = False) -> ParaphraseResult:
        history=self.generate_candidates(input_text); chosen=next((r for r in history if r["score"]>=self.config.score_threshold),None); last=history[-1]
        if chosen: output,status,used,selected=chosen["candidate"],"ACCEPTED",chosen["attempt"],chosen
        else: output,status,used,selected=input_text,"FALLBACK_ORIGINAL",len(history),last
        if verbose:
            for row in history: print(f"[Attempt {row['attempt']}] score={row['score']:.4f}")
        return ParaphraseResult(status=status,output=output,score=selected["score"],attempts_used=used,candidate=last["candidate"],score_breakdown=selected["score_breakdown"],history=[{k:v for k,v in r.items() if k!="score_breakdown"} for r in history])

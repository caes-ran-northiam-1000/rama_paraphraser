from dataclasses import dataclass
import os
def _float(name,default): return float(os.getenv(name,default))
def _int(name,default): return int(os.getenv(name,default))
@dataclass
class RamaConfig:
    generator_model: str="Vamsi/T5_Paraphrase_Paws"
    embedding_model: str="sentence-transformers/all-MiniLM-L6-v2"
    ranker_model: str|None=None
    device: str="auto"
    score_threshold: float=0.80
    max_retries: int=2
    semantic_weight: float=0.70
    novelty_weight: float=0.30
    min_novelty: float=0.10
    max_novelty: float=0.85
    max_input_chars: int=12000
    max_input_tokens: int=512
    max_output_tokens: int=256
    @classmethod
    def from_env(cls):
        return cls(generator_model=os.getenv("RAMA_GENERATOR_MODEL",cls.generator_model),embedding_model=os.getenv("RAMA_EMBEDDING_MODEL",cls.embedding_model),ranker_model=os.getenv("RAMA_RANKER_MODEL","").strip() or None,device=os.getenv("RAMA_DEVICE","auto"),score_threshold=_float("RAMA_SCORE_THRESHOLD",0.80),max_retries=_int("RAMA_MAX_RETRIES",2),semantic_weight=_float("RAMA_SEMANTIC_WEIGHT",0.70),novelty_weight=_float("RAMA_NOVELTY_WEIGHT",0.30),min_novelty=_float("RAMA_MIN_NOVELTY",0.10),max_novelty=_float("RAMA_MAX_NOVELTY",0.85),max_input_chars=_int("RAMA_MAX_INPUT_CHARS",12000))
    def validate(self):
        if not 0<=self.score_threshold<=1: raise ValueError("score_threshold must be between 0 and 1")
        if self.max_retries<1: raise ValueError("max_retries must be at least 1")
        if self.semantic_weight<0 or self.novelty_weight<0 or self.semantic_weight+self.novelty_weight<=0: raise ValueError("Scoring weights must be nonnegative and at least one positive")
        if not 0<=self.min_novelty<=self.max_novelty<=1: raise ValueError("Novelty bounds must satisfy 0 <= min <= max <= 1")
        if self.max_input_chars<1: raise ValueError("max_input_chars must be positive")

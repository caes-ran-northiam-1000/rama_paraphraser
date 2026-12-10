from rama.config import RamaConfig
from rama.pipeline import RamaParaphraserSystem
from rama.schemas import ScoreBreakdown


class FakeGenerator:
    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = 0

    def generate(self, text, attempt=1):
        value = self.outputs[self.calls]
        self.calls += 1
        return value


class FakeRanker:
    def __init__(self, scores):
        self.scores = scores
        self.calls = 0

    def score(self, original, candidate):
        score = self.scores[self.calls]
        self.calls += 1
        return ScoreBreakdown(score, 0.8, score, None, score)


def make_config(**kwargs):
    values = dict(
        score_threshold=0.8, max_retries=2, max_input_chars=1000,
        semantic_weight=0.7, novelty_weight=0.3
    )
    values.update(kwargs)
    return RamaConfig(**values)


def test_accepts_first_candidate():
    system = RamaParaphraserSystem(
        make_config(), FakeGenerator(["A rewritten sentence."]),
        FakeRanker([0.91])
    )
    result = system.process("Original sentence.")
    assert result.status == "ACCEPTED"
    assert result.output == "A rewritten sentence."
    assert result.attempts_used == 1


def test_retries_then_accepts():
    system = RamaParaphraserSystem(
        make_config(), FakeGenerator(["weak rewrite", "strong rewrite"]),
        FakeRanker([0.4, 0.88])
    )
    result = system.process("Original sentence.")
    assert result.status == "ACCEPTED"
    assert result.output == "strong rewrite"
    assert result.attempts_used == 2


def test_falls_back_to_original():
    original = "Keep this exact original."
    system = RamaParaphraserSystem(
        make_config(), FakeGenerator(["candidate one", "candidate two"]),
        FakeRanker([0.4, 0.5])
    )
    result = system.process(original)
    assert result.status == "FALLBACK_ORIGINAL"
    assert result.output == original
    assert result.attempts_used == 2


def test_rejects_empty_input():
    system = RamaParaphraserSystem(
        make_config(), FakeGenerator([]), FakeRanker([])
    )
    try:
        system.process("   ")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")

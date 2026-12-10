from rama.text_metrics import lexical_novelty, rouge_l_f1


def test_rouge_l_identical():
    assert rouge_l_f1("the cat sat", "the cat sat") == 1.0


def test_rouge_l_different():
    assert rouge_l_f1("the cat sat", "a dog ran") == 0.0


def test_exact_copy_has_zero_novelty():
    assert lexical_novelty("Same sentence.", "Same sentence.") == 0.0


def test_changed_sentence_has_novelty():
    assert lexical_novelty("The cat sat on the mat.", "A feline rested on a rug.") > 0

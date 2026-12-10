import csv
from rama.feedback_store import FeedbackStore

def test_feedback_is_saved_as_tsv_and_preserves_score(tmp_path):
    path=tmp_path/"feedback.tsv"; store=FeedbackStore(path)
    store.save("Original", "Rewrite", 0.73, "Preserves meaning")
    with path.open(encoding="utf-8",newline="") as f: rows=list(csv.DictReader(f,delimiter="\t"))
    assert len(rows)==1 and float(rows[0]["score"])==0.73
    assert rows[0]["feedback"]=="Preserves meaning"
    assert store.count()==1

def test_feedback_rejects_out_of_range_score(tmp_path):
    store=FeedbackStore(tmp_path/"feedback.tsv")
    try: store.save("a","b",1.1)
    except ValueError: pass
    else: raise AssertionError("Expected out-of-range score to fail")

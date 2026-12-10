
"""
python - <<'PY'
import pandas as pd

df = pd.read_csv("feedback.tsv", sep="\t")
df["score"] = pd.to_numeric(df["score"], errors="coerce")

df = df[
    df["original"].notna()
    & df["paraphrase"].notna()
    & df["score"].between(0, 1)
].copy()

df.to_csv("feedback_experiment.tsv", sep="\t", index=False)

print("Clean experiment rows:", len(df))
PY
"""
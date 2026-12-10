import pandas as pd

PATH = "feedback.tsv"

df = pd.read_csv(PATH, sep="\t", dtype=str)
required = {"original", "paraphrase", "score"}

missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns: {missing}")

for col in ("original", "paraphrase"):
    df[col] = df[col].fillna("").str.strip()

df["score"] = pd.to_numeric(df["score"], errors="coerce")

print("Rows:", len(df))
print("Missing/empty originals:", (df["original"] == "").sum())
print("Missing/empty paraphrases:", (df["paraphrase"] == "").sum())
print("Invalid scores:", df["score"].isna().sum())
print("Scores outside [0, 1]:", (~df["score"].between(0, 1)).sum())
print("Unique pairs:", df[["original", "paraphrase"]].drop_duplicates().shape[0])
print("Unique originals:", df["original"].nunique())
print("\nScore distribution:")
print(df["score"].describe())
print("\nScore histogram:")
print(df["score"].value_counts(bins=10, sort=False))
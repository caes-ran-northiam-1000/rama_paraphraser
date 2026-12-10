import pandas as pd

df = pd.read_csv("feedback.tsv", sep="\t", dtype=str)

df["score"] = pd.to_numeric(df["score"], errors="coerce")
df = df.dropna(subset=["score"])

pairs = (
    df.groupby(["original", "paraphrase"])
      .agg(
          count=("score", "size"),
          distinct_scores=("score", "nunique"),
          mean_score=("score", "mean"),
          min_score=("score", "min"),
          max_score=("score", "max"),
      )
      .reset_index()
)

print("\n=== DUPLICATE FREQUENCY ===")
print(pairs["count"].describe(percentiles=[.5, .9, .95, .99]))

print("\n=== PAIRS WITH DIFFERENT SCORES ===")
print(
    pairs[pairs["distinct_scores"] > 1]
    .sort_values("count", ascending=False)
    .head(20)
    .to_string(index=False)
)

print("\n=== MOST REPEATED PAIRS ===")
print(
    pairs.sort_values("count", ascending=False)
    .head(20)[
        ["count", "distinct_scores", "mean_score"]
    ].to_string(index=False)
)

print("\n=== SOURCE COUNTS ===")
print(df["source"].value_counts(dropna=False))

print("\n=== SCORE COUNTS PER UNIQUE PAIR ===")
print(
    pairs.groupby("mean_score")["count"]
    .sum()
    .sort_index()
)
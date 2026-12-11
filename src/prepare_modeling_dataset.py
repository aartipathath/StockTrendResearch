
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

SENTIMENT_FILE = Path("data/processed/daily_sentiment.csv")
MERGED_FILE = Path("data/processed/final_dataset.csv")
OUTPUT_FILE = Path("data/processed/modeling_dataset.csv")

# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

sentiment = pd.read_csv(SENTIMENT_FILE)
merged = pd.read_csv(MERGED_FILE)

sentiment["date"] = pd.to_datetime(sentiment["date"])
merged["date"] = pd.to_datetime(merged["date"])

# --------------------------------------------------
# 3. Find tweet coverage for each stock
# --------------------------------------------------

coverage = (
    sentiment.groupby("ticker")["date"]
    .agg(first_tweet="min", last_tweet="max")
    .reset_index()
)

print("Stocks with tweet coverage:", len(coverage))

# --------------------------------------------------
# 4. Merge coverage boundaries
# --------------------------------------------------

data = merged.merge(
    coverage,
    on="ticker",
    how="inner"
)

# --------------------------------------------------
# 5. Keep only dates within each stock's
#    observed tweet collection period
# --------------------------------------------------

data = data[
    (data["date"] >= data["first_tweet"]) &
    (data["date"] <= data["last_tweet"])
].copy()

# --------------------------------------------------
# 6. Handle days without observed tweets
# --------------------------------------------------

sentiment_columns = [
    "tweet_count",
    "mean_sentiment",
    "positive_count",
    "negative_count",
    "neutral_count"
]

data[sentiment_columns] = (
    data[sentiment_columns].fillna(0)
)

# --------------------------------------------------
# 7. Remove records without target labels
# --------------------------------------------------

data = data.dropna(
    subset=["target_open", "target_close"]
)

# --------------------------------------------------
# 8. Sort and save
# --------------------------------------------------

data = data.sort_values(
    ["ticker", "date"]
).reset_index(drop=True)

data = data.drop(
    columns=["first_tweet", "last_tweet"]
)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

data.to_csv(OUTPUT_FILE, index=False)

# --------------------------------------------------
# 9. Print results
# --------------------------------------------------

print("\nMODELLING DATASET CREATED")
print("Output:", OUTPUT_FILE)
print("Stocks:", data["ticker"].nunique())
print("Total records:", len(data))

print("\nDate range:")
print(data["date"].min(), "to", data["date"].max())

print("\nRecords with tweets:", (data["tweet_count"] > 0).sum())
print("Records without tweets:", (data["tweet_count"] == 0).sum())

print("\nTarget distributions:")
print(data[["target_open", "target_close"]].value_counts())

print("\nPreview:")
print(data.head(10).to_string(index=False))

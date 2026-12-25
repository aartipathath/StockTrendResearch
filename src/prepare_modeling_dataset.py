
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

SENTIMENT_FILE = DATA_DIR / "daily_sentiment.csv"

MERGED_FILE = DATA_DIR / "final_dataset.csv"

OUTPUT_FILE = DATA_DIR / "modeling_dataset.csv"


# ============================================================
# 2. CHECK INPUT FILES
# ============================================================

print("=" * 65)
print("PREPARING MODELLING DATASET")
print("=" * 65)

for file_path in [SENTIMENT_FILE, MERGED_FILE]:

    if not file_path.exists():

        raise FileNotFoundError(
            f"Required input file not found: {file_path}"
        )


# ============================================================
# 3. LOAD DATASETS
# ============================================================

print("\nLoading sentiment and stock-price datasets...")

sentiment = pd.read_csv(SENTIMENT_FILE)

merged = pd.read_csv(MERGED_FILE)

sentiment["date"] = pd.to_datetime(
    sentiment["date"],
    errors="coerce"
)

merged["date"] = pd.to_datetime(
    merged["date"],
    errors="coerce"
)

sentiment = sentiment.dropna(
    subset=["date", "ticker"]
)

merged = merged.dropna(
    subset=["date", "ticker"]
)

print("Sentiment dataset shape:", sentiment.shape)

print("Stock-price dataset shape:", merged.shape)


# ============================================================
# 4. VALIDATE SENTIMENT COLUMNS
# ============================================================

sentiment_columns = [
    "tweet_count",
    "mean_sentiment",
    "weighted_sentiment",
    "log_weighted_sentiment",
    "total_retweets",
    "tweets_with_retweets",
    "mean_retweets_per_tweet",
    "positive_count",
    "negative_count",
    "neutral_count",
    "malformed_lines"
]

missing_columns = [
    column
    for column in sentiment_columns
    if column not in sentiment.columns
]

if missing_columns:

    raise ValueError(
        "The daily sentiment dataset is missing columns: "
        f"{missing_columns}\n"
        "Run python src/preprocess_tweets.py first."
    )


# ============================================================
# 5. FIND TWEET COVERAGE
# ============================================================

coverage = (
    sentiment.groupby("ticker")["date"]
    .agg(
        first_tweet="min",
        last_tweet="max"
    )
    .reset_index()
)

print(
    "\nStocks with tweet coverage:",
    len(coverage)
)


# ============================================================
# 6. KEEP STOCKS WITH TWEET COVERAGE
# ============================================================

data = merged.merge(
    coverage,
    on="ticker",
    how="inner"
)

data = data[
    (data["date"] >= data["first_tweet"]) &
    (data["date"] <= data["last_tweet"])
].copy()


# ============================================================
# 7. MERGE SENTIMENT FEATURES
# ============================================================

# Remove old sentiment columns from the financial dataset
# so that the newly calculated features replace them.

old_sentiment_columns = [
    column
    for column in sentiment_columns
    if column in data.columns
]

if old_sentiment_columns:

    print(
        "\nReplacing existing sentiment columns:",
        old_sentiment_columns
    )

    data = data.drop(
        columns=old_sentiment_columns
    )

print("\nMerging updated sentiment features...")

data = data.merge(
    sentiment[
        ["ticker", "date"] + sentiment_columns
    ],
    on=["ticker", "date"],
    how="left",
    validate="one_to_one"
)


# ============================================================
# 8. HANDLE DAYS WITHOUT TWEETS
# ============================================================

# Missing tweet observations inside the collection period
# represent days without observed tweets.

fill_columns = [
    "tweet_count",
    "mean_sentiment",
    "weighted_sentiment",
    "log_weighted_sentiment",
    "total_retweets",
    "tweets_with_retweets",
    "mean_retweets_per_tweet",
    "positive_count",
    "negative_count",
    "neutral_count",
    "malformed_lines"
]

data[fill_columns] = data[fill_columns].fillna(0)


# ============================================================
# 9. REMOVE MISSING TARGETS
# ============================================================

required_targets = [
    "target_open",
    "target_close"
]

missing_targets = [
    column
    for column in required_targets
    if column not in data.columns
]

if missing_targets:

    raise ValueError(
        f"Missing target columns: {missing_targets}"
    )

original_rows = len(data)

data = data.dropna(
    subset=required_targets
).copy()

removed_rows = original_rows - len(data)


# ============================================================
# 10. SORT DATASET
# ============================================================

data = data.sort_values(
    ["ticker", "date"]
).reset_index(drop=True)

data = data.drop(
    columns=[
        "first_tweet",
        "last_tweet"
    ]
)


# ============================================================
# 11. SAVE MODELLING DATASET
# ============================================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

data.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# 12. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 65)
print("MODELLING DATASET CREATED SUCCESSFULLY")
print("=" * 65)

print("\nOutput file:")
print(OUTPUT_FILE)

print("\nDataset information:")

print("Stocks:", data["ticker"].nunique())

print("Total records:", len(data))

print("Total columns:", len(data.columns))

print("Dataset shape:", data.shape)

print("\nDate range:")

print(
    data["date"].min(),
    "to",
    data["date"].max()
)

print("\nRows removed due to missing targets:", removed_rows)

print("\nTweet coverage:")

print(
    "Records with tweets:",
    (data["tweet_count"] > 0).sum()
)

print(
    "Records without tweets:",
    (data["tweet_count"] == 0).sum()
)

print("\nRetweet statistics:")

print(
    data["total_retweets"].describe()
)

print("\nSentiment feature columns:")

print(
    [
        column
        for column in sentiment_columns
        if column in data.columns
    ]
)

print("\nTarget distributions:")

for target in required_targets:

    print(f"\n{target}:")

    print(
        data[target].value_counts().sort_index()
    )

print("\nDataset preview:")

print(
    data.head(10).to_string(
        index=False
    )
)

print("\n" + "=" * 65)
print("NEXT STEP: MODEL TRAINING")
print("=" * 65)

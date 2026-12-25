
import json
from pathlib import Path

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TWEET_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "stocknet-dataset"
    / "tweet"
    / "raw"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "daily_sentiment.csv"


# ============================================================
# 2. INITIALIZE VADER
# ============================================================

analyzer = SentimentIntensityAnalyzer()


# ============================================================
# 3. CALCULATE SENTIMENT
# ============================================================

def calculate_sentiment(text):
    """Return VADER compound sentiment score."""

    if not isinstance(text, str) or not text.strip():
        return None

    return analyzer.polarity_scores(text)["compound"]


# ============================================================
# 4. EXTRACT RETWEET COUNT
# ============================================================

def get_retweet_count(tweet):
    """
    Extract retweet engagement.

    For retweet wrappers, use the nested original tweet's
    retweet_count.

    For ordinary tweets, use the outer tweet's retweet_count.
    """

    retweeted_status = tweet.get("retweeted_status")

    if isinstance(retweeted_status, dict):
        count = retweeted_status.get("retweet_count")
    else:
        count = tweet.get("retweet_count")

    try:
        count = int(count)
        return max(count, 0)
    except (TypeError, ValueError):
        return 0


# ============================================================
# 5. PROCESS ONE DAILY TWEET FILE
# ============================================================

def process_tweet_file(file_path):

    ticker = file_path.parent.name
    date = file_path.stem

    sentiment_scores = []
    retweet_counts = []

    malformed_lines = 0
    nested_retweet_records = 0
    positive_retweet_counts = 0

    with file_path.open("r", encoding="utf-8") as file:

        for line in file:

            try:
                tweet = json.loads(line)

                if not isinstance(tweet, dict):
                    malformed_lines += 1
                    continue

                text = tweet.get("text", "")

                score = calculate_sentiment(text)

                if score is None:
                    continue

                retweet_count = get_retweet_count(tweet)

                if isinstance(tweet.get("retweeted_status"), dict):
                    nested_retweet_records += 1

                if retweet_count > 0:
                    positive_retweet_counts += 1

                sentiment_scores.append(score)
                retweet_counts.append(retweet_count)

            except (json.JSONDecodeError, AttributeError):
                malformed_lines += 1
                continue

    if not sentiment_scores:
        return None

    # Unweighted sentiment
    mean_sentiment = (
        sum(sentiment_scores) / len(sentiment_scores)
    )

    # Retweet weighting
    weights = [
        count + 1 for count in retweet_counts
    ]

    weighted_sentiment = (
        sum(
            score * weight
            for score, weight in zip(sentiment_scores, weights)
        )
        / sum(weights)
    )

    return {
        "ticker": ticker,
        "date": date,
        "tweet_count": len(sentiment_scores),
        "mean_sentiment": mean_sentiment,
        "weighted_sentiment": weighted_sentiment,
        "total_retweets": sum(retweet_counts),
        "mean_retweets_per_tweet": (
            sum(retweet_counts) / len(retweet_counts)
        ),
        "positive_count": sum(
            score > 0.05 for score in sentiment_scores
        ),
        "negative_count": sum(
            score < -0.05 for score in sentiment_scores
        ),
        "neutral_count": sum(
            -0.05 <= score <= 0.05
            for score in sentiment_scores
        ),
        "nested_retweet_records": nested_retweet_records,
        "tweets_with_retweets": positive_retweet_counts,
        "malformed_lines": malformed_lines
    }


# ============================================================
# 6. PROCESS ALL STOCKS AND DATES
# ============================================================

def main():

    if not TWEET_DIR.exists():
        raise FileNotFoundError(
            f"Tweet directory not found: {TWEET_DIR}"
        )

    tweet_files = sorted(
        path for path in TWEET_DIR.glob("*/*")
        if path.is_file()
    )

    print(f"Tweet files found: {len(tweet_files)}")

    results = []

    for index, file_path in enumerate(tweet_files, start=1):

        result = process_tweet_file(file_path)

        if result is not None:
            results.append(result)

        if index % 500 == 0:
            print(
                f"Processed {index}/{len(tweet_files)} files"
            )

    if not results:
        print("No usable tweets found.")
        return

    sentiment_df = pd.DataFrame(results)

    sentiment_df["date"] = pd.to_datetime(
        sentiment_df["date"],
        errors="coerce"
    )

    sentiment_df = sentiment_df.dropna(
        subset=["date"]
    )

    sentiment_df = sentiment_df.sort_values(
        ["ticker", "date"]
    ).reset_index(drop=True)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    sentiment_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # ========================================================
    # 7. DISPLAY RESULTS
    # ========================================================

    print("\n" + "=" * 60)
    print("TWEET PREPROCESSING COMPLETE")
    print("=" * 60)

    print("Stocks processed:", sentiment_df["ticker"].nunique())
    print("Daily records:", len(sentiment_df))

    print(
        "Total tweets:",
        sentiment_df["tweet_count"].sum()
    )

    print(
        "Total retweets:",
        sentiment_df["total_retweets"].sum()
    )

    print(
        "Tweets with positive retweet counts:",
        sentiment_df["tweets_with_retweets"].sum()
    )

    print(
        "Nested retweet records:",
        sentiment_df["nested_retweet_records"].sum()
    )

    print("\nRetweet statistics:")
    print(
        sentiment_df["total_retweets"].describe()
    )

    print("\nSentiment comparison:")
    print(
        sentiment_df[
            ["mean_sentiment", "weighted_sentiment"]
        ].describe().round(4)
    )

    print("\nPreview:")
    print(
        sentiment_df.head(10).to_string(index=False)
    )

    print("\nOutput saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()

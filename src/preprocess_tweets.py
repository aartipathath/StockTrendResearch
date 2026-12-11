
import json
from pathlib import Path

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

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


# --------------------------------------------------
# 2. INITIALIZE VADER
# --------------------------------------------------

analyzer = SentimentIntensityAnalyzer()


# --------------------------------------------------
# 3. CALCULATE SENTIMENT
# --------------------------------------------------

def calculate_sentiment(text):
    """Return VADER compound sentiment score."""

    if not isinstance(text, str) or not text.strip():
        return None

    scores = analyzer.polarity_scores(text)

    return scores["compound"]


# --------------------------------------------------
# 4. PROCESS ONE DAILY TWEET FILE
# --------------------------------------------------

def process_tweet_file(file_path):
    """Read tweets from one StockNet daily JSON file."""

    ticker = file_path.parent.name
    date = file_path.name

    sentiment_scores = []

    with file_path.open("r", encoding="utf-8") as file:
        for line in file:
            try:
                tweet = json.loads(line)

                text = tweet.get("text", "")

                score = calculate_sentiment(text)

                if score is not None:
                    sentiment_scores.append(score)

            except (json.JSONDecodeError, AttributeError):
                continue

    if not sentiment_scores:
        return None

    return {
        "ticker": ticker,
        "date": date,
        "tweet_count": len(sentiment_scores),
        "mean_sentiment": sum(sentiment_scores) / len(sentiment_scores),
        "positive_count": sum(s > 0.05 for s in sentiment_scores),
        "negative_count": sum(s < -0.05 for s in sentiment_scores),
        "neutral_count": sum(
            -0.05 <= s <= 0.05 for s in sentiment_scores
        ),
    }


# --------------------------------------------------
# 5. PROCESS ALL STOCKS AND DATES
# --------------------------------------------------

def main():

    if not TWEET_DIR.exists():
        raise FileNotFoundError(
            f"Tweet directory not found: {TWEET_DIR}"
        )

    tweet_files = [
        path for path in TWEET_DIR.glob("*/*")
        if path.is_file()
    ]

    print(f"Tweet files found: {len(tweet_files)}")

    results = []

    for index, file_path in enumerate(tweet_files, start=1):

        result = process_tweet_file(file_path)

        if result is not None:
            results.append(result)

        if index % 500 == 0:
            print(f"Processed {index}/{len(tweet_files)} files")

    if not results:
        print("No usable tweets found.")
        return

    sentiment_df = pd.DataFrame(results)

    sentiment_df["date"] = pd.to_datetime(
        sentiment_df["date"],
        errors="coerce"
    )

    sentiment_df = sentiment_df.dropna(subset=["date"])

    sentiment_df = sentiment_df.sort_values(
        ["ticker", "date"]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sentiment_df.to_csv(OUTPUT_FILE, index=False)

    print("\nPreprocessing complete!")
    print(f"Stocks processed: {sentiment_df['ticker'].nunique()}")
    print(f"Daily records: {len(sentiment_df)}")
    print(f"Total tweets processed: {sentiment_df['tweet_count'].sum()}")
    print(f"Output saved to: {OUTPUT_FILE}")

    print("\nPreview:")
    print(sentiment_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
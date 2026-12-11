
from pathlib import Path
import pandas as pd

# File paths
SENTIMENT_FILE = Path("data/processed/daily_sentiment.csv")
PRICE_FILE = Path("data/processed/daily_prices_with_labels.csv")

OUTPUT_FILE = Path("data/processed/final_dataset.csv")


def main():

    # Load both datasets
    sentiment = pd.read_csv(SENTIMENT_FILE)
    prices = pd.read_csv(PRICE_FILE)

    # Standardise dates
    sentiment["date"] = pd.to_datetime(sentiment["date"]).dt.strftime("%Y-%m-%d")
    prices["Date"] = pd.to_datetime(prices["Date"]).dt.strftime("%Y-%m-%d")

    # Rename price date column
    prices = prices.rename(columns={"Date": "date"})

    # Merge using stock ticker and date
    final_df = prices.merge(
        sentiment,
        on=["ticker", "date"],
        how="left"
    )

    # Fill missing sentiment features for days without tweets
    sentiment_columns = [
        "tweet_count",
        "mean_sentiment",
        "positive_count",
        "negative_count",
        "neutral_count"
    ]

    final_df[sentiment_columns] = final_df[sentiment_columns].fillna(0)

    # Remove observations without prediction labels
    final_df = final_df.dropna(
        subset=["target_open", "target_close"]
    )

    # Sort records
    final_df = final_df.sort_values(["ticker", "date"])

    # Save final dataset
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(OUTPUT_FILE, index=False)

    # Report
    print("\nDataset merging complete!")
    print("Stocks:", final_df["ticker"].nunique())
    print("Total records:", len(final_df))
    print("Days without tweets:", (final_df["tweet_count"] == 0).sum())
    print("Output:", OUTPUT_FILE)

    print("\nTarget distributions:")
    print(final_df[["target_open", "target_close"]].value_counts())

    print("\nDataset preview:")
    print(final_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
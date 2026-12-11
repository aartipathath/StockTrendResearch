
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PRICE_DIR = Path("data/raw/stocknet-dataset/price/raw")
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "daily_prices_with_labels.csv"


# --------------------------------------------------
# LOAD AND PROCESS STOCK PRICES
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_stocks = []

    price_files = sorted(PRICE_DIR.glob("*.csv"))

    print(f"Price files found: {len(price_files)}")

    for file in price_files:

        ticker = file.stem

        try:
            df = pd.read_csv(file)

            required_columns = ["Date", "Open", "Close"]

            if not all(col in df.columns for col in required_columns):
                print(f"Skipping {ticker}: required columns missing")
                continue

            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

            df["Open"] = pd.to_numeric(df["Open"], errors="coerce")
            df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

            df = df.dropna(subset=["Date", "Open", "Close"])

            df = df.sort_values("Date")
            df = df.drop_duplicates(subset=["Date"])

            # Identify the next trading day's opening price
            df["next_open"] = df["Open"].shift(-1)

            # Target 1: Next day's open vs today's open
            df["target_open"] = np.where(
                df["next_open"] > df["Open"], 1,
                np.where(df["next_open"] < df["Open"], 0, np.nan)
            )

            # Target 2: Next day's open vs today's close
            df["target_close"] = np.where(
                df["next_open"] > df["Close"], 1,
                np.where(df["next_open"] < df["Close"], 0, np.nan)
            )

            df["ticker"] = ticker

            all_stocks.append(df)

        except Exception as error:
            print(f"Error processing {ticker}: {error}")

    if not all_stocks:
        raise RuntimeError("No stock price files were successfully processed.")

    prices = pd.concat(all_stocks, ignore_index=True)

    prices = prices.sort_values(["ticker", "Date"])

    prices.to_csv(OUTPUT_FILE, index=False)

    print("\nPrice preprocessing complete!")
    print("Stocks processed:", prices["ticker"].nunique())
    print("Total price records:", len(prices))
    print("Output saved to:", OUTPUT_FILE)

    print("\nTarget 1 distribution:")
    print(prices["target_open"].value_counts(dropna=False))

    print("\nTarget 2 distribution:")
    print(prices["target_close"].value_counts(dropna=False))

    print("\nPreview:")
    print(prices.head(10).to_string(index=False))


if __name__ == "__main__":
    main()

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "modeling_dataset.csv"
OUTPUT_DIR = ROOT / "reports" / "tables"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = ["target_open", "target_close"]

RANDOM_STATE = 42
TRAIN_RATIO = 0.80


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_dataset():

    print("=" * 65)
    print("STOCK TREND PREDICTION - MODEL TRAINING")
    print("=" * 65)

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}\n"
            "Run prepare_modeling_dataset.py first."
        )

    df = pd.read_csv(DATA_FILE)

    required_columns = [
        "date",
        "ticker",
        "target_open",
        "target_close"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["date", "ticker"]
    ).copy()

    df = df.sort_values(
        ["date", "ticker"]
    ).reset_index(drop=True)

    print("\nDataset loaded successfully.")
    print("Dataset shape:", df.shape)
    print("Number of stocks:", df["ticker"].nunique())
    print("Date range:", df["date"].min(), "to", df["date"].max())

    return df


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================

def prepare_features(df):

    print("\nPreparing features...")

    # Convert retweet counts to numeric values.
    if "total_retweets" in df.columns:

        df["total_retweets"] = pd.to_numeric(
            df["total_retweets"],
            errors="coerce"
        ).fillna(0)

        # Log transformation reduces the effect of
        # extremely large retweet counts.
        df["log_total_retweets"] = np.log1p(
            df["total_retweets"].clip(lower=0)
        )

    else:
        df["total_retweets"] = 0
        df["log_total_retweets"] = 0

    # Add missing optional sentiment columns as zero.
    optional_sentiment_features = [
        "tweet_count",
        "mean_sentiment",
        "weighted_sentiment",
        "mean_retweets_per_tweet",
        "positive_count",
        "negative_count",
        "neutral_count"
    ]

    for column in optional_sentiment_features:

        if column not in df.columns:
            df[column] = 0

    # Numerical market and sentiment features.
    possible_numeric_features = [
        "Open",
        "High",
        "Low",
        "Close",
        "Adj Close",
        "Volume",
        "tweet_count",
        "mean_sentiment",
        "weighted_sentiment",
        "total_retweets",
        "log_total_retweets",
        "mean_retweets_per_tweet",
        "positive_count",
        "negative_count",
        "neutral_count"
    ]

    numeric_features = [
        col for col in possible_numeric_features
        if col in df.columns
    ]

    # Stock ticker is treated as a categorical variable.
    categorical_features = ["ticker"]

    # Convert numeric features safely.
    for column in numeric_features:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    feature_columns = (
        numeric_features + categorical_features
    )

    X = df[feature_columns].copy()

    print("\nNumerical features:")
    print(numeric_features)

    print("\nCategorical features:")
    print(categorical_features)

    print("\nTotal features:", len(feature_columns))

    return df, X, numeric_features, categorical_features


# ============================================================
# 4. PREPROCESSING PIPELINE
# ============================================================

def create_preprocessor(
    numeric_features,
    categorical_features
):

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_features
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        ]
    )

    return preprocessor


# ============================================================
# 5. DEFINE MACHINE LEARNING MODELS
# ============================================================

def create_models():

    models = {

        "KNN": KNeighborsClassifier(
            n_neighbors=5
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE,
            max_depth=10,
            min_samples_leaf=10
        ),

        "SVM": SVC(
            kernel="rbf",
            C=1.0
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced"
        ),

        "Naive Bayes": GaussianNB(),

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE,
            class_weight="balanced"
        )

    }

    return models


# ============================================================
# 6. CHRONOLOGICAL TRAIN-TEST SPLIT
# ============================================================

def chronological_split(df, X, y):

    unique_dates = np.sort(
        df["date"].dropna().unique()
    )

    if len(unique_dates) < 2:
        raise ValueError(
            "Not enough unique dates for a chronological split."
        )

    split_position = int(
        len(unique_dates) * TRAIN_RATIO
    )

    split_position = max(
        1,
        min(split_position, len(unique_dates) - 1)
    )

    cutoff_date = unique_dates[split_position]

    train_mask = df["date"] < cutoff_date
    test_mask = df["date"] >= cutoff_date

    X_train = X.loc[train_mask]
    X_test = X.loc[test_mask]

    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]

    print("\nTraining period:")
    print(df.loc[train_mask, "date"].min())
    print("to")
    print(df.loc[train_mask, "date"].max())

    print("\nTesting period:")
    print(df.loc[test_mask, "date"].min())
    print("to")
    print(df.loc[test_mask, "date"].max())

    print("\nTraining observations:", len(X_train))
    print("Testing observations:", len(X_test))

    return X_train, X_test, y_train, y_test


# ============================================================
# 7. TRAIN AND EVALUATE MODELS
# ============================================================

def train_and_evaluate(
    df,
    X,
    numeric_features,
    categorical_features
):

    results = []

    models = create_models()

    for target in TARGETS:

        print("\n" + "=" * 65)
        print("EXPERIMENT:", target.upper())
        print("=" * 65)

        y = pd.to_numeric(
            df[target],
            errors="coerce"
        )

        valid_mask = y.notna()

        df_target = df.loc[valid_mask].copy()
        X_target = X.loc[valid_mask].copy()
        y_target = y.loc[valid_mask].astype(int)

        print("\nNumber of observations:", len(y_target))
        print("\nClass distribution:")
        print(y_target.value_counts().sort_index())

        X_train, X_test, y_train, y_test = chronological_split(
            df_target,
            X_target,
            y_target
        )

        if y_train.nunique() < 2:
            print(
                "Skipping target: training data contains "
                "only one class."
            )
            continue

        if y_test.nunique() < 2:
            print(
                "Warning: test data contains only one class. "
                "Precision, recall and F1 may be less informative."
            )

        for model_name, classifier in models.items():

            print("\n" + "-" * 50)
            print("Training:", model_name)

            preprocessor = create_preprocessor(
                numeric_features,
                categorical_features
            )

            pipeline = Pipeline(
                steps=[
                    ("preprocessing", preprocessor),
                    ("classifier", classifier)
                ]
            )

            try:

                pipeline.fit(
                    X_train,
                    y_train
                )

                predictions = pipeline.predict(
                    X_test
                )

                accuracy = accuracy_score(
                    y_test,
                    predictions
                )

                precision = precision_score(
                    y_test,
                    predictions,
                    zero_division=0
                )

                recall = recall_score(
                    y_test,
                    predictions,
                    zero_division=0
                )

                f1 = f1_score(
                    y_test,
                    predictions,
                    zero_division=0
                )

                result = {
                    "target": target,
                    "model": model_name,
                    "accuracy": accuracy,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "train_samples": len(X_train),
                    "test_samples": len(X_test)
                }

                results.append(result)

                print(f"Accuracy:  {accuracy:.4f}")
                print(f"Precision: {precision:.4f}")
                print(f"Recall:    {recall:.4f}")
                print(f"F1-score:  {f1:.4f}")

                print("\nClassification report:")
                print(
                    classification_report(
                        y_test,
                        predictions,
                        zero_division=0
                    )
                )

            except Exception as error:

                print(
                    f"Error training {model_name}: {error}"
                )


    return pd.DataFrame(results)


# ============================================================
# 8. SAVE RESULTS
# ============================================================

def save_results(results_df):

    if results_df.empty:
        print("\nNo model results were generated.")
        return

    results_df = results_df.sort_values(
        by=["target", "f1"],
        ascending=[True, False]
    )

    output_file = (
        OUTPUT_DIR / "model_comparison.csv"
    )

    results_df.to_csv(
        output_file,
        index=False
    )

    print("\n" + "=" * 65)
    print("MODEL TRAINING COMPLETED")
    print("=" * 65)

    print("\nMODEL COMPARISON:")
    print(
        results_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nBest models by target:")

    best_models = (
        results_df.sort_values(
            ["target", "f1"],
            ascending=[True, False]
        )
        .groupby("target")
        .first()
        .reset_index()
    )

    print(
        best_models[
            ["target", "model", "accuracy", "f1"]
        ].to_string(index=False)
    )

    print("\nResults saved to:")
    print(output_file)


# ============================================================
# 9. MAIN PROGRAM
# ============================================================

def main():

    df = load_dataset()

    df, X, numeric_features, categorical_features = (
        prepare_features(df)
    )

    results_df = train_and_evaluate(
        df,
        X,
        numeric_features,
        categorical_features
    )

    save_results(results_df)


if __name__ == "__main__":
    main()

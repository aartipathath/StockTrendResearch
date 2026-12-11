
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate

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
N_SPLITS = 10


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("Loading modelling dataset...")

df = pd.read_csv(DATA_FILE)

print("Dataset shape:", df.shape)
print("Number of stocks:", df["ticker"].nunique())


# ============================================================
# 3. SELECT FEATURES
# ============================================================

# Numerical features
numeric_features = [
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
    "tweet_count",
    "mean_sentiment",
    "positive_count",
    "negative_count",
    "neutral_count"
]

# Categorical feature
categorical_features = ["ticker"]

feature_columns = numeric_features + categorical_features

missing_columns = [
    column for column in feature_columns + TARGETS
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

X = df[feature_columns].copy()

print("\nFeatures selected:")
print(feature_columns)

# Ensure numerical features are numeric
X[numeric_features] = X[numeric_features].apply(
    pd.to_numeric, errors="coerce"
)

# Fill any unexpected missing values using median
X[numeric_features] = X[numeric_features].fillna(
    X[numeric_features].median()
)

X[categorical_features] = X[categorical_features].fillna("UNKNOWN")


# ============================================================
# 4. PREPROCESSING
# ============================================================

# Support both newer and older scikit-learn versions
try:
    ticker_encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )
except TypeError:
    ticker_encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse=False
    )

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numeric_features
        ),
        (
            "categorical",
            ticker_encoder,
            categorical_features
        )
    ],
    sparse_threshold=0
)


# ============================================================
# 5. DEFINE CLASSIFIERS
# ============================================================

models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),

    "Decision Tree": DecisionTreeClassifier(
        random_state=RANDOM_STATE
    ),

    "SVM": SVC(kernel="rbf"),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Naive Bayes": GaussianNB(),

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE
    )
}


# ============================================================
# 6. CROSS-VALIDATION CONFIGURATION
# ============================================================

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}


# ============================================================
# 7. TRAIN AND EVALUATE MODELS
# ============================================================

results = []

for target in TARGETS:

    print("\n" + "=" * 60)
    print(f"EXPERIMENT: {target.upper()}")
    print("=" * 60)

    y = pd.to_numeric(df[target], errors="coerce")

    valid_rows = y.notna()

    X_target = X.loc[valid_rows]
    y_target = y.loc[valid_rows].astype(int)

    print("Number of observations:", len(y_target))
    print("Class distribution:")
    print(y_target.value_counts())

    for model_name, classifier in models.items():

        print(f"\nTraining {model_name}...")

        pipeline = Pipeline(
            steps=[
                ("preprocessing", preprocessor),
                ("classifier", classifier)
            ]
        )

        scores = cross_validate(
            pipeline,
            X_target,
            y_target,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False
        )

        result = {
            "target": target,
            "model": model_name,
            "accuracy": scores["test_accuracy"].mean(),
            "precision": scores["test_precision"].mean(),
            "recall": scores["test_recall"].mean(),
            "f1": scores["test_f1"].mean()
        }

        results.append(result)

        print(
            f"Accuracy:  {result['accuracy']:.4f}\n"
            f"Precision: {result['precision']:.4f}\n"
            f"Recall:    {result['recall']:.4f}\n"
            f"F1-score:  {result['f1']:.4f}"
        )


# ============================================================
# 8. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=["target", "f1"],
    ascending=[True, False]
)

output_file = OUTPUT_DIR / "model_comparison.csv"

results_df.to_csv(output_file, index=False)

print("\n" + "=" * 60)
print("EXPERIMENTS COMPLETED")
print("=" * 60)

print(results_df.to_string(index=False))

print(f"\nResults saved to: {output_file}")
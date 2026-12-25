# Stock Trend Prediction Using Sentiment Analysis and Machine Learning

## 1. Project Overview

This research project investigates whether machine learning models can predict stock price movements by combining historical stock market data with sentiment extracted from Twitter posts.

The project is an adaptation of the research paper *Stock Trend Prediction Using Sentiment Analysis* (2023). It uses the StockNet dataset to examine the relationship between social media sentiment and stock price movements.

The primary objective is to evaluate and compare different machine learning classification algorithms for predicting short-term stock market trends.

## 2. Research Objectives

- Analyse the relationship between Twitter sentiment and stock price movements.
- Extract daily sentiment information from tweets using VADER sentiment analysis.
- Combine sentiment indicators with historical stock market features.
- Train and evaluate six machine learning classification models.
- Compare model performance using standard classification metrics.
- Investigate whether sentiment information contributes to stock trend prediction.

## 3. Dataset

The project uses the **StockNet dataset**, which contains historical stock prices and associated Twitter posts.

The research uses:
- 87 stocks with available tweet and price data.
- Twitter posts collected during the dataset's available period.
- Historical stock market information, including opening price, closing price, high, low, adjusted closing price, and trading volume.

The tweet data and stock price data are processed separately and subsequently merged using stock ticker and date.

**Note:** The raw and processed datasets are excluded from this GitHub repository. They must be obtained and processed locally before running the experiments.

## 4. Methodology

The research follows the following pipeline:

### Step 1: Tweet Preprocessing
- Load the StockNet Twitter dataset.
- Clean and preprocess tweet text.
- Apply VADER sentiment analysis.
- Classify tweets as positive, negative, or neutral.
- Aggregate sentiment information by stock and date.

### Step 2: Stock Price Preprocessing
- Load historical stock price information.
- Process daily stock market records.
- Generate two prediction targets.

### Step 3: Dataset Integration
- Merge daily sentiment information with stock price information.
- Combine records using stock ticker and date.
- Prepare the final modelling dataset.

### Step 4: Model Training

Six classification algorithms are implemented:

1. K-Nearest Neighbours (KNN)
2. Decision Tree
3. Support Vector Machine (SVM)
4. Random Forest
5. Gaussian Naive Bayes
6. Logistic Regression

### Step 5: Model Evaluation

The models are evaluated using stratified 10-fold cross-validation with shuffling.

The evaluation metrics include:
- Accuracy
- Precision
- Recall
- F1-score

## 5. Prediction Targets

Two prediction targets are investigated:

**Target 1 – Next-Day Opening Price vs. Current Opening Price**

Predicts whether the next trading day's opening price will be higher than the current trading day's opening price.

**Target 2 – Next-Day Opening Price vs. Current Closing Price**

Predicts whether the next trading day's opening price will be higher than the current trading day's closing price.

Both targets are treated as binary classification problems.

## 6. Project Structure

```text
StockTrendResearch/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── reports/
│   ├── figures/
│   └── tables/
│       └── model_comparison.csv
│
├── src/
│   ├── preprocess_tweets.py
│   ├── preprocess_prices.py
│   ├── merge_dataset.py
│   ├── prepare_modeling_dataset.py
│   └── train_models.py
│
├── tests/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 7. Technologies and Libraries

- Python
- Pandas
- NumPy
- Scikit-learn
- VADER Sentiment Analysis
- Matplotlib
- Seaborn

## 8. Installation and Execution

### Prerequisites

- Python 3.x
- Git
- VS Code (recommended)

### Step 1: Clone the repository

```bash
git clone https://github.com/aartipathath/StockTrendResearch.git
cd StockTrendResearch
```

### Step 2: Create a virtual environment

```bash
python3 -m venv .venv
```

Activate it on macOS:

```bash
source .venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Prepare the dataset

Obtain the StockNet dataset and place its raw files in the expected directory:

```text
data/raw/stocknet-dataset/
```

### Step 5: Execute the preprocessing pipeline

Run the scripts in the following order from the project root:

```bash
python src/preprocess_tweets.py
python src/preprocess_prices.py
python src/merge_dataset.py
python src/prepare_modeling_dataset.py
```

### Step 6: Train and evaluate the models

```bash
python src/train_models.py
```

The model comparison results are saved to:

```text
reports/tables/model_comparison.csv
```

## 9. Research Limitations

- The project uses Twitter data rather than combining Twitter posts with financial news.
- VADER is used for tweet sentiment analysis.
- The dataset covers a different time period and stock universe from the original research paper.
- Shuffled stratified cross-validation may introduce temporal dependence between training and testing observations.
- Stock market movements are influenced by numerous external factors that are not fully represented in the dataset.

Therefore, this project should be considered a methodological adaptation of the original research rather than an exact reproduction.

## 10. Expected Research Contribution

This project aims to evaluate the usefulness of social media sentiment as an additional information source for stock market prediction.

By comparing six classification algorithms across two prediction targets, the research seeks to identify differences in predictive performance and investigate the potential contribution of sentiment-based features to financial machine learning.

## 11. References

Xiao, Q. and Ihnaini, B. (2023). *Stock Trend Prediction Using Sentiment Analysis*. PMC PubMed Central.

Link: https://doi.org/10.7717/peerj-cs.1293](https://pmc.ncbi.nlm.nih.gov/articles/PMC10403218/

StockNet Dataset: https://github.com/yumoxu/stocknet-dataset

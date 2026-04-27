# COVID-19 Vaccine Hesitancy Analysis

A comprehensive NLP and machine learning project analyzing COVID-19 vaccine hesitancy from social media data (Twitter/X).

## Project Overview

This project implements methodologies from:
- **"Vaccine Sentiment via NLP" (2021)** - Sentiment analysis approaches
- **"Hesitancy Clustering" (2022)** - Clustering techniques for profiling

### Key Features
- Sentiment analysis using VADER (optimized for social media)
- Text preprocessing pipeline for tweets
- K-Means clustering for hesitancy profiling
- Multiple classification models (XGBoost, Random Forest, SVM, etc.)
- Comprehensive visualizations

## Project Structure

```
vaccine_hesitancy/
├── config/                 # Configuration settings
├── data/
│   ├── raw/               # Original Kaggle dataset
│   └── processed/         # Cleaned data
├── notebooks/
│   ├── 01_eda.ipynb                    # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb          # Text Preprocessing
│   ├── 03_sentiment_clustering.ipynb   # Sentiment & Clustering
│   └── 04_classification.ipynb         # Model Training
├── src/                   # Source modules
│   ├── data_loader.py     # Dataset loading
│   ├── preprocessor.py    # Text cleaning
│   ├── feature_extractor.py  # TF-IDF, Word2Vec
│   ├── sentiment_analyzer.py # VADER sentiment
│   ├── clusterer.py       # K-Means clustering
│   ├── classifiers.py     # ML models
│   └── visualizer.py      # Plotting utilities
├── models/trained/        # Saved models
├── reports/figures/       # Visualizations
├── scripts/
│   ├── download_data.py   # Kaggle download
│   ├── run_pipeline.py    # End-to-end pipeline
│   └── predict.py         # Inference interface
└── requirements.txt
```

## Setup

### 1. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download NLTK Data

```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('punkt')"
```

### 4. Download Dataset

**Option A: Using Kaggle API**
```bash
# Setup Kaggle credentials first (see https://www.kaggle.com/docs/api)
python scripts/download_data.py
```

**Option B: Manual Download**
1. Go to: https://www.kaggle.com/datasets/gpreda/all-covid19-vaccines-tweets
2. Download and extract to `data/raw/`

## Usage

### Run Full Pipeline

```bash
python scripts/run_pipeline.py --sample-size 50000
```

### Run Notebooks

```bash
jupyter notebook notebooks/
```

Start with `01_eda.ipynb` and proceed sequentially.

### Make Predictions

```bash
# Single text
python scripts/predict.py "I'm excited to get my vaccine!"

# Interactive mode
python scripts/predict.py --interactive

# From file
python scripts/predict.py --file tweets.txt
```

## Methodology

### 1. Data Preprocessing
- URL, mention, and hashtag removal
- Lowercasing and punctuation removal
- Stopword removal and lemmatization

### 2. Sentiment Analysis
- VADER sentiment analyzer (social media optimized)
- Classification: Positive (>0.05), Neutral, Negative (<-0.05)

### 3. Feature Extraction
- TF-IDF vectorization (5000 features, unigrams + bigrams)
- Optional: Word2Vec embeddings

### 4. Clustering
- K-Means clustering (optimal k via silhouette score)
- PCA visualization
- Cluster interpretation via top terms

### 5. Classification
- Models: XGBoost (best), Random Forest, SVM, Logistic Regression
- Evaluation: Accuracy, Precision, Recall, F1-score
- Cross-validation and hyperparameter tuning

## Results

After training on the Kaggle Vaccine Tweets dataset:
- **Best Model**: XGBoost Classifier
- **Expected F1 Score**: ~0.75-0.85 (varies with sample size)
- **Clustering**: 3-4 distinct hesitancy profiles identified

## File Outputs

| File | Description |
|------|-------------|
| `models/trained/xgb_classifier.pkl` | Trained XGBoost model |
| `models/trained/vectorizer.pkl` | TF-IDF vectorizer |
| `reports/figures/*.png` | Visualizations |
| `data/processed/*.csv` | Processed datasets |

## References

1. Kaggle Dataset: [All COVID-19 Vaccines Tweets](https://www.kaggle.com/datasets/gpreda/all-covid19-vaccines-tweets)
2. VADER Sentiment: Hutto, C.J. & Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text.

## License

This project is for educational purposes.

## Author

Research Project - COVID Vaccine Hesitancy Analysis

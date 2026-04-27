"""
Sentiment analysis for vaccine-related tweets.
"""
import pandas as pd
import numpy as np
from typing import Optional
from tqdm import tqdm


class SentimentAnalyzer:
    """
    Analyze sentiment using VADER and TextBlob.
    VADER is preferred for social media text.
    """

    def __init__(self, method: str = "vader"):
        """
        Initialize the sentiment analyzer.

        Args:
            method: "vader", "textblob", or "both".
        """
        self.method = method
        self._vader_analyzer = None
        self._init_analyzer()

    def _init_analyzer(self):
        """Initialize the sentiment analysis tools."""
        if self.method in ("vader", "both"):
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self._vader_analyzer = SentimentIntensityAnalyzer()

    def analyze_text(self, text: str) -> dict:
        """
        Analyze sentiment of a single text.

        Args:
            text: Input text string.

        Returns:
            Dictionary with sentiment scores.
        """
        result = {}

        if self.method in ("vader", "both"):
            vader_scores = self._vader_analyzer.polarity_scores(text)
            result.update({
                "compound": vader_scores["compound"],
                "positive": vader_scores["pos"],
                "negative": vader_scores["neg"],
                "neutral": vader_scores["neu"]
            })

        if self.method in ("textblob", "both"):
            from textblob import TextBlob
            blob = TextBlob(text)
            result.update({
                "polarity": blob.sentiment.polarity,
                "subjectivity": blob.sentiment.subjectivity
            })

        return result

    @staticmethod
    def categorize_sentiment(
        score: float,
        positive_threshold: float = 0.05,
        negative_threshold: float = -0.05
    ) -> str:
        """
        Categorize sentiment based on score.

        Args:
            score: Sentiment score (compound or polarity).
            positive_threshold: Threshold for positive sentiment.
            negative_threshold: Threshold for negative sentiment.

        Returns:
            "Positive", "Negative", or "Neutral".
        """
        if score > positive_threshold:
            return "Positive"
        elif score < negative_threshold:
            return "Negative"
        return "Neutral"

    def analyze_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str = "clean_text",
        positive_threshold: float = 0.05,
        negative_threshold: float = -0.05,
        show_progress: bool = True
    ) -> pd.DataFrame:
        """
        Analyze sentiment for an entire DataFrame.

        Args:
            df: Input DataFrame.
            text_column: Column containing text to analyze.
            positive_threshold: Threshold for positive sentiment.
            negative_threshold: Threshold for negative sentiment.
            show_progress: Show progress bar.

        Returns:
            DataFrame with sentiment columns added.
        """
        df = df.copy()

        print(f"Analyzing sentiment using {self.method.upper()}...")

        texts = df[text_column].tolist()
        results = []

        iterator = tqdm(texts, desc="Sentiment analysis") if show_progress else texts
        for text in iterator:
            results.append(self.analyze_text(str(text)))

        # Add sentiment columns based on method
        if self.method in ("vader", "both"):
            df["compound"] = [r.get("compound", 0) for r in results]
            df["vader_positive"] = [r.get("positive", 0) for r in results]
            df["vader_negative"] = [r.get("negative", 0) for r in results]
            df["vader_neutral"] = [r.get("neutral", 0) for r in results]
            # Categorize based on compound score
            df["sentiment"] = df["compound"].apply(
                lambda x: self.categorize_sentiment(x, positive_threshold, negative_threshold)
            )

        if self.method in ("textblob", "both"):
            df["polarity"] = [r.get("polarity", 0) for r in results]
            df["subjectivity"] = [r.get("subjectivity", 0) for r in results]
            if self.method == "textblob":
                df["sentiment"] = df["polarity"].apply(
                    lambda x: self.categorize_sentiment(x, positive_threshold, negative_threshold)
                )

        # Print distribution
        print("\nSentiment Distribution:")
        print(df["sentiment"].value_counts())

        return df

    def get_sentiment_summary(self, df: pd.DataFrame) -> dict:
        """
        Get summary statistics for sentiment analysis.

        Args:
            df: DataFrame with sentiment columns.

        Returns:
            Dictionary with summary statistics.
        """
        summary = {
            "total_documents": len(df),
            "sentiment_distribution": df["sentiment"].value_counts().to_dict(),
            "sentiment_percentages": (df["sentiment"].value_counts(normalize=True) * 100).round(2).to_dict()
        }

        if "compound" in df.columns:
            summary["compound_stats"] = {
                "mean": df["compound"].mean(),
                "std": df["compound"].std(),
                "min": df["compound"].min(),
                "max": df["compound"].max()
            }

        if "polarity" in df.columns:
            summary["polarity_stats"] = {
                "mean": df["polarity"].mean(),
                "std": df["polarity"].std(),
                "min": df["polarity"].min(),
                "max": df["polarity"].max()
            }

        return summary


def analyze_sentiment(
    df: pd.DataFrame,
    text_column: str = "clean_text",
    method: str = "vader"
) -> pd.DataFrame:
    """
    Convenience function to analyze sentiment.

    Args:
        df: DataFrame with text data.
        text_column: Column containing text.
        method: "vader", "textblob", or "both".

    Returns:
        DataFrame with sentiment columns.
    """
    analyzer = SentimentAnalyzer(method=method)
    return analyzer.analyze_dataframe(df, text_column=text_column)

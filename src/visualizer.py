"""
Visualization utilities for vaccine hesitancy analysis.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, Union, List
from wordcloud import WordCloud


class Visualizer:
    """
    Visualization tools for EDA, sentiment analysis, clustering, and model evaluation.
    """

    # Color schemes
    SENTIMENT_COLORS = {
        "Positive": "#2ecc71",
        "Neutral": "#3498db",
        "Negative": "#e74c3c"
    }

    def __init__(self, figsize: tuple = (12, 8), style: str = "seaborn-v0_8-whitegrid"):
        """
        Initialize the visualizer.

        Args:
            figsize: Default figure size.
            style: Matplotlib style.
        """
        self.figsize = figsize
        try:
            plt.style.use(style)
        except OSError:
            plt.style.use("seaborn-whitegrid")
        sns.set_palette("husl")

    def plot_sentiment_distribution(
        self,
        df: pd.DataFrame,
        sentiment_column: str = "sentiment",
        title: str = "Sentiment Distribution of Vaccine Tweets",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot sentiment distribution as a bar chart.

        Args:
            df: DataFrame with sentiment data.
            sentiment_column: Column containing sentiment labels.
            title: Plot title.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        counts = df[sentiment_column].value_counts()
        colors = [self.SENTIMENT_COLORS.get(s, "#95a5a6") for s in counts.index]

        bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="black", linewidth=0.5)

        ax.set_xlabel("Sentiment", fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")

        # Add count labels on bars
        for bar, count in zip(bars, counts.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + len(df) * 0.01,
                f"{count:,}\n({count/len(df)*100:.1f}%)",
                ha="center",
                fontsize=10
            )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Figure saved to {save_path}")

        return fig

    def plot_wordcloud(
        self,
        texts: List[str],
        title: str = "Word Cloud",
        max_words: int = 200,
        colormap: str = "viridis",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Generate and plot a word cloud.

        Args:
            texts: List of text documents.
            title: Plot title.
            max_words: Maximum number of words.
            colormap: Matplotlib colormap.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        text = " ".join(texts)

        wordcloud = WordCloud(
            width=1600,
            height=800,
            background_color="white",
            max_words=max_words,
            colormap=colormap,
            contour_width=1,
            contour_color="steelblue"
        ).generate(text)

        fig, ax = plt.subplots(figsize=(16, 8))
        ax.imshow(wordcloud, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(title, fontsize=16, fontweight="bold")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Figure saved to {save_path}")

        return fig

    def plot_wordclouds_by_sentiment(
        self,
        df: pd.DataFrame,
        text_column: str = "clean_text",
        sentiment_column: str = "sentiment",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot word clouds for each sentiment category.

        Args:
            df: DataFrame with text and sentiment.
            text_column: Column containing text.
            sentiment_column: Column containing sentiment.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        sentiments = ["Positive", "Neutral", "Negative"]
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        for ax, sentiment in zip(axes, sentiments):
            texts = df[df[sentiment_column] == sentiment][text_column].tolist()
            if texts:
                text = " ".join(texts)
                wordcloud = WordCloud(
                    width=800,
                    height=400,
                    background_color="white",
                    max_words=100,
                    colormap="coolwarm" if sentiment == "Negative" else "Greens" if sentiment == "Positive" else "Blues"
                ).generate(text)
                ax.imshow(wordcloud, interpolation="bilinear")
            ax.axis("off")
            ax.set_title(f"{sentiment} Tweets", fontsize=14, fontweight="bold")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Figure saved to {save_path}")

        return fig

    def plot_sentiment_time_series(
        self,
        df: pd.DataFrame,
        date_column: str = "date",
        sentiment_column: str = "sentiment",
        freq: str = "W",
        title: str = "Vaccine Sentiment Trends Over Time",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot sentiment trends over time.

        Args:
            df: DataFrame with date and sentiment.
            date_column: Column containing dates.
            sentiment_column: Column containing sentiment.
            freq: Resampling frequency (D=daily, W=weekly, M=monthly).
            title: Plot title.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        df_copy = df.copy()
        df_copy[date_column] = pd.to_datetime(df_copy[date_column])
        df_copy.set_index(date_column, inplace=True)

        # Resample and count sentiments
        sentiment_counts = df_copy.groupby([pd.Grouper(freq=freq), sentiment_column]).size().unstack(fill_value=0)

        fig, ax = plt.subplots(figsize=(14, 6))

        for col in sentiment_counts.columns:
            ax.plot(
                sentiment_counts.index,
                sentiment_counts[col],
                label=col,
                color=self.SENTIMENT_COLORS.get(col, "#95a5a6"),
                linewidth=2
            )

        ax.set_xlabel("Date", fontsize=12)
        ax.set_ylabel("Tweet Count", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(loc="upper left")
        plt.xticks(rotation=45)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Figure saved to {save_path}")

        return fig

    def plot_clusters(
        self,
        features_2d: np.ndarray,
        labels: np.ndarray,
        title: str = "Cluster Visualization",
        method: str = "PCA",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot 2D cluster visualization.

        Args:
            features_2d: 2D feature matrix from dimensionality reduction.
            labels: Cluster labels.
            title: Plot title.
            method: Dimensionality reduction method used.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        scatter = ax.scatter(
            features_2d[:, 0],
            features_2d[:, 1],
            c=labels,
            cmap="Set1",
            alpha=0.6,
            s=30,
            edgecolors="white",
            linewidths=0.5
        )

        ax.set_xlabel(f"{method} Component 1", fontsize=12)
        ax.set_ylabel(f"{method} Component 2", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")

        legend = ax.legend(*scatter.legend_elements(), title="Clusters", loc="upper right")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Figure saved to {save_path}")

        return fig

    def plot_elbow(
        self,
        k_values: list,
        inertias: list,
        silhouettes: list,
        optimal_k: int,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot elbow curve and silhouette scores.

        Args:
            k_values: List of k values tested.
            inertias: Inertia values for each k.
            silhouettes: Silhouette scores for each k.
            optimal_k: Optimal k value.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Elbow plot
        axes[0].plot(k_values, inertias, "bo-", linewidth=2, markersize=8)
        axes[0].axvline(x=optimal_k, color="r", linestyle="--", label=f"Optimal k={optimal_k}")
        axes[0].set_xlabel("Number of Clusters (k)", fontsize=12)
        axes[0].set_ylabel("Inertia", fontsize=12)
        axes[0].set_title("Elbow Method", fontsize=14, fontweight="bold")
        axes[0].legend()

        # Silhouette plot
        axes[1].plot(k_values, silhouettes, "go-", linewidth=2, markersize=8)
        axes[1].axvline(x=optimal_k, color="r", linestyle="--", label=f"Optimal k={optimal_k}")
        axes[1].set_xlabel("Number of Clusters (k)", fontsize=12)
        axes[1].set_ylabel("Silhouette Score", fontsize=12)
        axes[1].set_title("Silhouette Analysis", fontsize=14, fontweight="bold")
        axes[1].legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Figure saved to {save_path}")

        return fig

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        labels: Optional[list] = None,
        title: str = "Confusion Matrix",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot confusion matrix heatmap.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            labels: Class labels.
            title: Plot title.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        from sklearn.metrics import confusion_matrix

        cm = confusion_matrix(y_true, y_pred)
        if labels is None:
            labels = np.unique(y_true)

        fig, ax = plt.subplots(figsize=(10, 8))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            ax=ax
        )

        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("Actual", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Figure saved to {save_path}")

        return fig

    def plot_feature_importance(
        self,
        importance: np.ndarray,
        feature_names: list,
        top_n: int = 20,
        title: str = "Feature Importance",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot feature importance for tree-based models.

        Args:
            importance: Feature importance values.
            feature_names: Names of features.
            top_n: Number of top features to show.
            title: Plot title.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        # Get top n features
        indices = np.argsort(importance)[-top_n:]

        fig, ax = plt.subplots(figsize=(10, 8))

        ax.barh(
            range(len(indices)),
            importance[indices],
            color="steelblue",
            edgecolor="black",
            linewidth=0.5
        )
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([feature_names[i] for i in indices])
        ax.set_xlabel("Feature Importance", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Figure saved to {save_path}")

        return fig

    def plot_model_comparison(
        self,
        comparison_df: pd.DataFrame,
        metric: str = "F1",
        title: str = "Model Comparison",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot model comparison bar chart.

        Args:
            comparison_df: DataFrame with model comparison data.
            metric: Metric to compare.
            title: Plot title.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        colors = sns.color_palette("husl", len(comparison_df))
        bars = ax.bar(comparison_df["Model"], comparison_df[metric], color=colors, edgecolor="black", linewidth=0.5)

        ax.set_xlabel("Model", fontsize=12)
        ax.set_ylabel(metric, fontsize=12)
        ax.set_title(f"{title} by {metric} Score", fontsize=14, fontweight="bold")
        ax.set_ylim(0, 1)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.,
                height + 0.01,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=10
            )

        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Figure saved to {save_path}")

        return fig

    def plot_cluster_sentiment_heatmap(
        self,
        df: pd.DataFrame,
        cluster_column: str = "cluster",
        sentiment_column: str = "sentiment",
        title: str = "Cluster-Sentiment Distribution",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot heatmap of sentiment distribution across clusters.

        Args:
            df: DataFrame with cluster and sentiment data.
            cluster_column: Column with cluster labels.
            sentiment_column: Column with sentiment labels.
            title: Plot title.
            save_path: Path to save the figure.

        Returns:
            Matplotlib figure.
        """
        # Create cross-tabulation
        cross_tab = pd.crosstab(df[cluster_column], df[sentiment_column], normalize="index") * 100

        fig, ax = plt.subplots(figsize=(10, 6))

        sns.heatmap(
            cross_tab,
            annot=True,
            fmt=".1f",
            cmap="YlOrRd",
            ax=ax,
            cbar_kws={"label": "Percentage (%)"}
        )

        ax.set_xlabel("Sentiment", fontsize=12)
        ax.set_ylabel("Cluster", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Figure saved to {save_path}")

        return fig

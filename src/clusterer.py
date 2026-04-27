"""
Clustering algorithms for vaccine hesitancy profiling.
"""
import numpy as np
import pandas as pd
from typing import Optional, Union
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


class HesitancyClusterer:
    """
    Clustering for identifying vaccine hesitancy profiles.
    Supports K-Means, DBSCAN, and Hierarchical clustering.
    """

    def __init__(
        self,
        method: str = "kmeans",
        n_clusters: int = 3,
        random_state: int = 42
    ):
        """
        Initialize the clusterer.

        Args:
            method: "kmeans", "dbscan", or "hierarchical".
            n_clusters: Number of clusters (for kmeans and hierarchical).
            random_state: Random seed for reproducibility.
        """
        self.method = method
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.labels_ = None

    def fit_predict(
        self,
        features: Union[np.ndarray, "scipy.sparse.spmatrix"],
        scale: bool = False
    ) -> np.ndarray:
        """
        Fit clustering model and return cluster labels.

        Args:
            features: Feature matrix (dense or sparse).
            scale: Whether to standardize features first.

        Returns:
            Cluster labels for each sample.
        """
        # Convert sparse to dense if needed
        if hasattr(features, "toarray"):
            features = features.toarray()

        # Scale if requested
        if scale:
            features = self.scaler.fit_transform(features)

        # Initialize model based on method
        if self.method == "kmeans":
            self.model = KMeans(
                n_clusters=self.n_clusters,
                random_state=self.random_state,
                n_init=10,
                max_iter=300
            )
        elif self.method == "dbscan":
            self.model = DBSCAN(
                eps=0.5,
                min_samples=5,
                metric="cosine"
            )
        elif self.method == "hierarchical":
            self.model = AgglomerativeClustering(
                n_clusters=self.n_clusters,
                linkage="ward"
            )
        else:
            raise ValueError(f"Unknown method: {self.method}")

        print(f"Fitting {self.method.upper()} clustering...")
        self.labels_ = self.model.fit_predict(features)

        # Print cluster distribution
        unique, counts = np.unique(self.labels_, return_counts=True)
        print("\nCluster Distribution:")
        for label, count in zip(unique, counts):
            print(f"  Cluster {label}: {count:,} samples ({count/len(self.labels_)*100:.1f}%)")

        return self.labels_

    def find_optimal_k(
        self,
        features: Union[np.ndarray, "scipy.sparse.spmatrix"],
        k_range: tuple = (2, 11),
        scale: bool = False
    ) -> dict:
        """
        Find optimal number of clusters using elbow and silhouette methods.

        Args:
            features: Feature matrix.
            k_range: Range of k values to test (min, max).
            scale: Whether to standardize features.

        Returns:
            Dictionary with k values, inertias, and silhouette scores.
        """
        # Convert sparse to dense if needed
        if hasattr(features, "toarray"):
            features = features.toarray()

        # Scale if requested
        if scale:
            features = self.scaler.fit_transform(features)

        k_values = list(range(k_range[0], k_range[1]))
        inertias = []
        silhouettes = []

        print(f"Finding optimal k in range {k_range}...")
        for k in k_values:
            kmeans = KMeans(
                n_clusters=k,
                random_state=self.random_state,
                n_init=10
            )
            labels = kmeans.fit_predict(features)
            inertias.append(kmeans.inertia_)
            silhouettes.append(silhouette_score(features, labels))
            print(f"  k={k}: silhouette={silhouettes[-1]:.4f}")

        optimal_k = k_values[np.argmax(silhouettes)]
        print(f"\nOptimal k (by silhouette): {optimal_k}")

        return {
            "k_values": k_values,
            "inertias": inertias,
            "silhouettes": silhouettes,
            "optimal_k": optimal_k
        }

    def get_cluster_metrics(
        self,
        features: Union[np.ndarray, "scipy.sparse.spmatrix"],
        labels: Optional[np.ndarray] = None
    ) -> dict:
        """
        Calculate clustering evaluation metrics.

        Args:
            features: Feature matrix.
            labels: Cluster labels (uses self.labels_ if None).

        Returns:
            Dictionary with evaluation metrics.
        """
        if labels is None:
            labels = self.labels_

        if labels is None:
            raise ValueError("No labels provided. Run fit_predict first.")

        # Convert sparse to dense
        if hasattr(features, "toarray"):
            features = features.toarray()

        # Filter out noise points (-1) for metrics
        valid_mask = labels >= 0
        valid_features = features[valid_mask]
        valid_labels = labels[valid_mask]

        metrics = {
            "n_clusters": len(np.unique(valid_labels)),
            "n_samples": len(labels),
            "n_noise_points": np.sum(labels < 0)
        }

        if len(np.unique(valid_labels)) > 1:
            metrics["silhouette_score"] = silhouette_score(valid_features, valid_labels)
            metrics["calinski_harabasz_score"] = calinski_harabasz_score(valid_features, valid_labels)
            metrics["davies_bouldin_score"] = davies_bouldin_score(valid_features, valid_labels)

        return metrics

    def get_cluster_top_terms(
        self,
        feature_names: list,
        n_terms: int = 10
    ) -> dict:
        """
        Get top terms for each cluster (for K-Means only).

        Args:
            feature_names: List of feature names from vectorizer.
            n_terms: Number of top terms to return.

        Returns:
            Dictionary mapping cluster ID to top terms.
        """
        if self.method != "kmeans":
            raise ValueError("Top terms only available for K-Means clustering")

        if self.model is None:
            raise ValueError("Model not fitted. Run fit_predict first.")

        cluster_terms = {}
        order_centroids = self.model.cluster_centers_.argsort()[:, ::-1]

        for cluster_id in range(self.n_clusters):
            top_indices = order_centroids[cluster_id, :n_terms]
            terms = [feature_names[i] for i in top_indices]
            cluster_terms[cluster_id] = terms

        return cluster_terms

    def get_cluster_summary(
        self,
        df: pd.DataFrame,
        cluster_column: str = "cluster",
        sentiment_column: str = "sentiment",
        score_column: Optional[str] = "compound"
    ) -> pd.DataFrame:
        """
        Get summary statistics for each cluster.

        Args:
            df: DataFrame with cluster labels and sentiment.
            cluster_column: Column with cluster labels.
            sentiment_column: Column with sentiment categories.
            score_column: Column with numeric sentiment scores.

        Returns:
            Summary DataFrame.
        """
        summary_data = []

        for cluster_id in sorted(df[cluster_column].unique()):
            cluster_df = df[df[cluster_column] == cluster_id]

            row = {
                "cluster": cluster_id,
                "count": len(cluster_df),
                "percentage": len(cluster_df) / len(df) * 100
            }

            # Sentiment distribution
            sentiment_dist = cluster_df[sentiment_column].value_counts(normalize=True) * 100
            for sentiment in ["Positive", "Neutral", "Negative"]:
                row[f"pct_{sentiment.lower()}"] = sentiment_dist.get(sentiment, 0)

            # Average sentiment score
            if score_column and score_column in df.columns:
                row["avg_score"] = cluster_df[score_column].mean()

            summary_data.append(row)

        return pd.DataFrame(summary_data)


def reduce_dimensions(
    features: Union[np.ndarray, "scipy.sparse.spmatrix"],
    n_components: int = 2,
    method: str = "pca"
) -> np.ndarray:
    """
    Reduce dimensionality for visualization.

    Args:
        features: Feature matrix.
        n_components: Number of output dimensions.
        method: "pca", "tsne", or "umap".

    Returns:
        Reduced feature matrix.
    """
    # Convert sparse to dense
    if hasattr(features, "toarray"):
        features = features.toarray()

    print(f"Reducing dimensions using {method.upper()}...")

    if method == "pca":
        reducer = PCA(n_components=n_components, random_state=42)
        reduced = reducer.fit_transform(features)
        print(f"Explained variance ratio: {reducer.explained_variance_ratio_.sum():.2%}")

    elif method == "tsne":
        from sklearn.manifold import TSNE
        reducer = TSNE(
            n_components=n_components,
            random_state=42,
            perplexity=30,
            n_iter=1000
        )
        reduced = reducer.fit_transform(features)

    elif method == "umap":
        import umap
        reducer = umap.UMAP(
            n_components=n_components,
            random_state=42,
            n_neighbors=15,
            min_dist=0.1
        )
        reduced = reducer.fit_transform(features)

    else:
        raise ValueError(f"Unknown method: {method}")

    return reduced

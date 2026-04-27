#!/usr/bin/env python3
"""
End-to-end pipeline for COVID Vaccine Hesitancy Analysis.

This script runs the complete analysis pipeline:
1. Load data
2. Preprocess text
3. Extract features
4. Analyze sentiment
5. Perform clustering
6. Train classification models
7. Generate visualizations
8. Save results

Usage:
    python scripts/run_pipeline.py [--sample-size 50000] [--skip-clustering] [--skip-training]
"""
import argparse
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run the Vaccine Hesitancy Analysis Pipeline"
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=50000,
        help="Number of samples to process (default: 50000, use 0 for full dataset)"
    )
    parser.add_argument(
        "--skip-clustering",
        action="store_true",
        help="Skip clustering analysis"
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip model training"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Custom output directory for results"
    )
    return parser.parse_args()


def run_pipeline(args):
    """Run the complete analysis pipeline."""
    from config.settings import config
    from src.data_loader import VaccineTweetLoader
    from src.preprocessor import TextPreprocessor
    from src.feature_extractor import FeatureExtractor
    from src.sentiment_analyzer import SentimentAnalyzer
    from src.clusterer import HesitancyClusterer, reduce_dimensions
    from src.classifiers import HesitancyClassifier, ModelEvaluator, train_and_evaluate_models
    from src.visualizer import Visualizer
    from sklearn.model_selection import train_test_split
    import pandas as pd

    # Setup
    config.ensure_dirs()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 70)
    print("COVID VACCINE HESITANCY ANALYSIS PIPELINE")
    print("=" * 70)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Sample size: {args.sample_size if args.sample_size > 0 else 'Full dataset'}")
    print()

    # 1. Load Data
    print("\n" + "=" * 50)
    print("STEP 1: Loading Data")
    print("=" * 50)

    loader = VaccineTweetLoader(config.dataset_path)
    sample_size = args.sample_size if args.sample_size > 0 else None
    df = loader.load(sample_size=sample_size)
    print(f"Loaded {len(df):,} tweets")

    # 2. Preprocess Text
    print("\n" + "=" * 50)
    print("STEP 2: Preprocessing Text")
    print("=" * 50)

    preprocessor = TextPreprocessor()
    df = preprocessor.process_dataframe(df, text_column="text")
    print(f"Preprocessed {len(df):,} tweets")

    # 3. Sentiment Analysis
    print("\n" + "=" * 50)
    print("STEP 3: Sentiment Analysis")
    print("=" * 50)

    sentiment_analyzer = SentimentAnalyzer(method="vader")
    df = sentiment_analyzer.analyze_dataframe(df, text_column="clean_text")
    sentiment_summary = sentiment_analyzer.get_sentiment_summary(df)
    print(f"\nSentiment Summary: {sentiment_summary['sentiment_percentages']}")

    # 4. Feature Extraction
    print("\n" + "=" * 50)
    print("STEP 4: Feature Extraction (TF-IDF)")
    print("=" * 50)

    extractor = FeatureExtractor()
    X_tfidf = extractor.fit_tfidf(
        df["clean_text"].tolist(),
        max_features=config.TFIDF_MAX_FEATURES,
        max_df=config.TFIDF_MAX_DF,
        min_df=config.TFIDF_MIN_DF
    )
    feature_names = extractor.get_feature_names("tfidf")

    # Save vectorizer
    vectorizer_path = config.MODELS_PATH / "vectorizer.pkl"
    extractor.save(vectorizer_path)

    # 5. Clustering (optional)
    if not args.skip_clustering:
        print("\n" + "=" * 50)
        print("STEP 5: Clustering Analysis")
        print("=" * 50)

        clusterer = HesitancyClusterer(method="kmeans", n_clusters=config.N_CLUSTERS)

        # Find optimal k
        k_results = clusterer.find_optimal_k(X_tfidf, k_range=config.CLUSTER_K_RANGE)

        # Fit with optimal or default k
        optimal_k = k_results.get("optimal_k", config.N_CLUSTERS)
        clusterer.n_clusters = optimal_k
        df["cluster"] = clusterer.fit_predict(X_tfidf)

        # Get cluster metrics
        metrics = clusterer.get_cluster_metrics(X_tfidf)
        print(f"\nClustering Metrics: Silhouette Score = {metrics.get('silhouette_score', 'N/A'):.4f}")

        # Get top terms per cluster
        cluster_terms = clusterer.get_cluster_top_terms(feature_names, n_terms=10)
        print("\nTop terms per cluster:")
        for cluster_id, terms in cluster_terms.items():
            print(f"  Cluster {cluster_id}: {', '.join(terms[:5])}")

        # Cluster summary
        cluster_summary = clusterer.get_cluster_summary(df)
        print("\nCluster Summary:")
        print(cluster_summary.to_string(index=False))

    # 6. Classification (optional)
    if not args.skip_training:
        print("\n" + "=" * 50)
        print("STEP 6: Classification Model Training")
        print("=" * 50)

        # Prepare data
        y = df["sentiment"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X_tfidf,
            y,
            test_size=config.TEST_SIZE,
            random_state=config.RANDOM_STATE,
            stratify=y
        )

        print(f"Training set: {X_train.shape[0]:,} samples")
        print(f"Test set: {X_test.shape[0]:,} samples")

        # Train models
        best_classifier, evaluator, comparison = train_and_evaluate_models(
            X_train, X_test, y_train, y_test,
            model_names=["xgboost", "random_forest", "logistic_regression"]
        )

        # Save best model
        model_path = config.MODELS_PATH / "best_model.pkl"
        best_classifier.save(model_path)
        print(f"\nBest model saved to: {model_path}")

        # Save XGBoost specifically (as in original code snippet)
        xgb_classifier = HesitancyClassifier("xgboost")
        xgb_classifier.train(X_train, y_train)
        xgb_path = config.MODELS_PATH / "xgb_classifier.pkl"
        xgb_classifier.save(xgb_path)
        print(f"XGBoost model saved to: {xgb_path}")

    # 7. Generate Visualizations
    print("\n" + "=" * 50)
    print("STEP 7: Generating Visualizations")
    print("=" * 50)

    viz = Visualizer()

    # Sentiment distribution
    viz.plot_sentiment_distribution(
        df,
        save_path=str(config.REPORTS_PATH / "sentiment_distribution.png")
    )

    # Word cloud
    viz.plot_wordcloud(
        df["clean_text"].tolist(),
        save_path=str(config.REPORTS_PATH / "wordcloud.png")
    )

    # Word clouds by sentiment
    viz.plot_wordclouds_by_sentiment(
        df,
        save_path=str(config.REPORTS_PATH / "wordclouds_by_sentiment.png")
    )

    # Cluster visualization (if clustering was performed)
    if not args.skip_clustering:
        # Reduce dimensions for visualization
        X_2d = reduce_dimensions(X_tfidf, n_components=2, method="pca")
        df["pca_x"] = X_2d[:, 0]
        df["pca_y"] = X_2d[:, 1]

        viz.plot_clusters(
            X_2d,
            df["cluster"].values,
            title=f"K-Means Clustering (k={optimal_k})",
            save_path=str(config.REPORTS_PATH / "clusters.png")
        )

        viz.plot_elbow(
            k_results["k_values"],
            k_results["inertias"],
            k_results["silhouettes"],
            optimal_k,
            save_path=str(config.REPORTS_PATH / "elbow_plot.png")
        )

        viz.plot_cluster_sentiment_heatmap(
            df,
            save_path=str(config.REPORTS_PATH / "cluster_sentiment_heatmap.png")
        )

    # Model comparison (if training was performed)
    if not args.skip_training:
        viz.plot_model_comparison(
            comparison,
            save_path=str(config.REPORTS_PATH / "model_comparison.png")
        )

        # Confusion matrix for best model
        y_pred = best_classifier.predict(X_test)
        viz.plot_confusion_matrix(
            y_test,
            y_pred,
            title=f"Confusion Matrix - {best_classifier.model_name}",
            save_path=str(config.REPORTS_PATH / "confusion_matrix.png")
        )

    # 8. Save processed data
    print("\n" + "=" * 50)
    print("STEP 8: Saving Results")
    print("=" * 50)

    # Save processed DataFrame
    processed_path = config.PROCESSED_DATA_PATH / f"processed_tweets_{timestamp}.csv"
    df.to_csv(processed_path, index=False)
    print(f"Processed data saved to: {processed_path}")

    # Save model comparison
    if not args.skip_training:
        comparison_path = config.REPORTS_PATH.parent / "results" / "model_comparison.csv"
        comparison_path.parent.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(comparison_path, index=False)
        print(f"Model comparison saved to: {comparison_path}")

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nResults saved to: {config.REPORTS_PATH}")
    print(f"Models saved to: {config.MODELS_PATH}")

    return df, evaluator if not args.skip_training else None


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)

"""
Feature extraction for text vectorization.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Union
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer


class FeatureExtractor:
    """
    Extract features from text using TF-IDF or Word2Vec embeddings.
    """

    def __init__(self):
        """Initialize the feature extractor."""
        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self.count_vectorizer: Optional[CountVectorizer] = None
        self.word2vec_model = None

    def fit_tfidf(
        self,
        texts: list,
        max_features: int = 5000,
        max_df: float = 0.9,
        min_df: int = 5,
        ngram_range: tuple = (1, 2),
        stop_words: str = "english"
    ) -> np.ndarray:
        """
        Fit TF-IDF vectorizer and transform texts.

        Args:
            texts: List of text documents.
            max_features: Maximum number of features.
            max_df: Ignore terms with document frequency > max_df.
            min_df: Ignore terms with document frequency < min_df.
            ngram_range: Range of n-grams to extract.
            stop_words: Stop words to remove.

        Returns:
            TF-IDF feature matrix as numpy array.
        """
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            max_df=max_df,
            min_df=min_df,
            ngram_range=ngram_range,
            stop_words=stop_words,
            sublinear_tf=True  # Apply sublinear tf scaling
        )

        print(f"Fitting TF-IDF vectorizer on {len(texts):,} documents...")
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)

        print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
        return tfidf_matrix

    def transform_tfidf(self, texts: list) -> np.ndarray:
        """
        Transform texts using fitted TF-IDF vectorizer.

        Args:
            texts: List of text documents.

        Returns:
            TF-IDF feature matrix.
        """
        if self.tfidf_vectorizer is None:
            raise ValueError("TF-IDF vectorizer not fitted. Call fit_tfidf first.")
        return self.tfidf_vectorizer.transform(texts)

    def fit_count_vectorizer(
        self,
        texts: list,
        max_features: int = 5000,
        max_df: float = 0.9,
        min_df: int = 5,
        stop_words: str = "english"
    ) -> np.ndarray:
        """
        Fit Count vectorizer (for topic modeling).

        Args:
            texts: List of text documents.
            max_features: Maximum number of features.
            max_df: Ignore terms with document frequency > max_df.
            min_df: Ignore terms with document frequency < min_df.
            stop_words: Stop words to remove.

        Returns:
            Document-term matrix.
        """
        self.count_vectorizer = CountVectorizer(
            max_features=max_features,
            max_df=max_df,
            min_df=min_df,
            stop_words=stop_words
        )

        print(f"Fitting Count vectorizer on {len(texts):,} documents...")
        count_matrix = self.count_vectorizer.fit_transform(texts)

        print(f"Count matrix shape: {count_matrix.shape}")
        return count_matrix

    def fit_word2vec(
        self,
        texts: list,
        vector_size: int = 100,
        window: int = 5,
        min_count: int = 5,
        workers: int = 4
    ) -> np.ndarray:
        """
        Fit Word2Vec model and create document embeddings.

        Args:
            texts: List of text documents.
            vector_size: Dimensionality of word vectors.
            window: Context window size.
            min_count: Minimum word frequency.
            workers: Number of worker threads.

        Returns:
            Document embeddings matrix.

        Note:
            Requires gensim package. Install with: pip install gensim
        """
        try:
            from gensim.models import Word2Vec
        except ImportError:
            raise ImportError(
                "gensim is required for Word2Vec. Install with: pip install gensim\n"
                "Note: gensim requires Python 3.10-3.12 (not compatible with Python 3.14)"
            )

        # Tokenize texts
        tokenized = [text.split() for text in texts]

        print(f"Training Word2Vec on {len(tokenized):,} documents...")
        self.word2vec_model = Word2Vec(
            sentences=tokenized,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            workers=workers,
            seed=42
        )

        # Create document embeddings (average of word vectors)
        doc_vectors = []
        for tokens in tokenized:
            vectors = [
                self.word2vec_model.wv[word]
                for word in tokens
                if word in self.word2vec_model.wv
            ]
            if vectors:
                doc_vectors.append(np.mean(vectors, axis=0))
            else:
                doc_vectors.append(np.zeros(vector_size))

        embeddings = np.array(doc_vectors)
        print(f"Document embeddings shape: {embeddings.shape}")
        return embeddings

    def get_feature_names(self, vectorizer_type: str = "tfidf") -> list:
        """
        Get feature names from the fitted vectorizer.

        Args:
            vectorizer_type: "tfidf" or "count".

        Returns:
            List of feature names.
        """
        if vectorizer_type == "tfidf" and self.tfidf_vectorizer:
            return list(self.tfidf_vectorizer.get_feature_names_out())
        elif vectorizer_type == "count" and self.count_vectorizer:
            return list(self.count_vectorizer.get_feature_names_out())
        return []

    def get_top_features(
        self,
        tfidf_matrix: np.ndarray,
        top_n: int = 20
    ) -> pd.DataFrame:
        """
        Get top features by average TF-IDF score.

        Args:
            tfidf_matrix: TF-IDF feature matrix.
            top_n: Number of top features to return.

        Returns:
            DataFrame with top features and scores.
        """
        if self.tfidf_vectorizer is None:
            raise ValueError("TF-IDF vectorizer not fitted.")

        feature_names = self.get_feature_names("tfidf")
        mean_tfidf = np.array(tfidf_matrix.mean(axis=0)).flatten()

        # Get top indices
        top_indices = mean_tfidf.argsort()[-top_n:][::-1]

        return pd.DataFrame({
            "feature": [feature_names[i] for i in top_indices],
            "tfidf_score": [mean_tfidf[i] for i in top_indices]
        })

    def save(self, filepath: Union[str, Path], include_w2v: bool = False):
        """
        Save the fitted vectorizers.

        Args:
            filepath: Path to save the vectorizer.
            include_w2v: Include Word2Vec model (larger file).
        """
        data = {
            "tfidf_vectorizer": self.tfidf_vectorizer,
            "count_vectorizer": self.count_vectorizer,
        }
        if include_w2v and self.word2vec_model:
            data["word2vec_model"] = self.word2vec_model

        joblib.dump(data, filepath)
        print(f"Vectorizers saved to {filepath}")

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "FeatureExtractor":
        """
        Load saved vectorizers.

        Args:
            filepath: Path to the saved vectorizer.

        Returns:
            FeatureExtractor instance with loaded vectorizers.
        """
        data = joblib.load(filepath)
        extractor = cls()
        extractor.tfidf_vectorizer = data.get("tfidf_vectorizer")
        extractor.count_vectorizer = data.get("count_vectorizer")
        extractor.word2vec_model = data.get("word2vec_model")
        return extractor

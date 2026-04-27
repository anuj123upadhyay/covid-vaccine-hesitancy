"""
Project configuration settings for COVID Vaccine Hesitancy Analysis.
"""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    """Centralized configuration for the project."""

    # Base paths
    BASE_DIR: Path = field(default_factory=lambda: Path(__file__).parent.parent)

    # Data paths
    RAW_DATA_PATH: Path = field(default_factory=lambda: Path(__file__).parent.parent / "data" / "raw")
    PROCESSED_DATA_PATH: Path = field(default_factory=lambda: Path(__file__).parent.parent / "data" / "processed")
    MODELS_PATH: Path = field(default_factory=lambda: Path(__file__).parent.parent / "models" / "trained")
    REPORTS_PATH: Path = field(default_factory=lambda: Path(__file__).parent.parent / "reports" / "figures")

    # Dataset filename
    DATASET_FILENAME: str = "vaccination_all_tweets.csv"

    # Data processing
    SAMPLE_SIZE: int = 50000  # Set to None for full dataset (millions of rows)
    TEST_SIZE: float = 0.2
    RANDOM_STATE: int = 42

    # Text preprocessing
    MIN_WORD_LENGTH: int = 2

    # Feature extraction
    TFIDF_MAX_FEATURES: int = 5000
    TFIDF_MAX_DF: float = 0.9
    TFIDF_MIN_DF: int = 5
    TFIDF_NGRAM_RANGE: tuple = (1, 2)

    # Word2Vec
    W2V_VECTOR_SIZE: int = 100
    W2V_WINDOW: int = 5
    W2V_MIN_COUNT: int = 5

    # Sentiment thresholds
    POSITIVE_THRESHOLD: float = 0.05
    NEGATIVE_THRESHOLD: float = -0.05

    # Clustering
    N_CLUSTERS: int = 3
    CLUSTER_K_RANGE: tuple = (2, 11)

    # Model training
    CV_FOLDS: int = 5
    N_JOBS: int = -1

    # XGBoost default parameters
    XGB_N_ESTIMATORS: int = 100
    XGB_MAX_DEPTH: int = 6
    XGB_LEARNING_RATE: float = 0.1

    @property
    def dataset_path(self) -> Path:
        """Full path to the dataset."""
        return self.RAW_DATA_PATH / self.DATASET_FILENAME

    def ensure_dirs(self):
        """Create all necessary directories."""
        for path in [self.RAW_DATA_PATH, self.PROCESSED_DATA_PATH,
                     self.MODELS_PATH, self.REPORTS_PATH]:
            path.mkdir(parents=True, exist_ok=True)


# Global config instance
config = Config()

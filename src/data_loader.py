"""
Data loading utilities for the Vaccine Tweets dataset.
"""
import pandas as pd
from pathlib import Path
from typing import Optional, Generator
from tqdm import tqdm


class VaccineTweetLoader:
    """
    Loader for the Kaggle COVID Vaccine Tweets dataset.
    Handles large datasets with memory-efficient chunking.
    """

    def __init__(self, filepath: str | Path):
        """
        Initialize the data loader.

        Args:
            filepath: Path to the CSV dataset file.
        """
        self.filepath = Path(filepath)
        if not self.filepath.exists():
            raise FileNotFoundError(
                f"Dataset not found at {self.filepath}. "
                "Run 'python scripts/download_data.py' to download."
            )

    def load(
        self,
        sample_size: Optional[int] = None,
        columns: Optional[list] = None,
        random_state: int = 42
    ) -> pd.DataFrame:
        """
        Load the dataset or a sample of it.

        Args:
            sample_size: Number of rows to sample. None for full dataset.
            columns: Specific columns to load. None for all columns.
            random_state: Random seed for reproducible sampling.

        Returns:
            DataFrame with the loaded data.
        """
        print(f"Loading data from {self.filepath}...")

        # Load with optional column selection
        df = pd.read_csv(
            self.filepath,
            usecols=columns,
            parse_dates=["date"] if columns is None or "date" in (columns or []) else None,
            low_memory=False
        )

        # Drop rows with missing text
        initial_size = len(df)
        df.dropna(subset=["text"], inplace=True)
        dropped = initial_size - len(df)
        if dropped > 0:
            print(f"Dropped {dropped:,} rows with missing text")

        # Sample if requested
        if sample_size and sample_size < len(df):
            df = df.sample(n=sample_size, random_state=random_state)
            print(f"Sampled {sample_size:,} rows from {initial_size:,} total")
        else:
            print(f"Loaded {len(df):,} rows")

        return df.reset_index(drop=True)

    def load_chunks(
        self,
        chunksize: int = 100000,
        columns: Optional[list] = None
    ) -> Generator[pd.DataFrame, None, None]:
        """
        Memory-efficient loading using chunks.

        Args:
            chunksize: Number of rows per chunk.
            columns: Specific columns to load.

        Yields:
            DataFrame chunks.
        """
        print(f"Loading data in chunks of {chunksize:,}...")

        chunks = pd.read_csv(
            self.filepath,
            usecols=columns,
            chunksize=chunksize,
            low_memory=False
        )

        for chunk in tqdm(chunks, desc="Processing chunks"):
            # Drop missing text
            chunk.dropna(subset=["text"], inplace=True)
            yield chunk

    def get_info(self) -> dict:
        """
        Get dataset information without loading the full file.

        Returns:
            Dictionary with dataset metadata.
        """
        # Read just the first few rows to get column info
        sample = pd.read_csv(self.filepath, nrows=5)

        # Count total rows (memory efficient)
        with open(self.filepath, "r", encoding="utf-8", errors="ignore") as f:
            total_rows = sum(1 for _ in f) - 1  # Subtract header

        return {
            "filepath": str(self.filepath),
            "total_rows": total_rows,
            "columns": list(sample.columns),
            "dtypes": sample.dtypes.to_dict(),
            "file_size_mb": self.filepath.stat().st_size / (1024 * 1024)
        }


def load_sample_data(filepath: str | Path, n: int = 10000) -> pd.DataFrame:
    """
    Convenience function to load a sample of the dataset.

    Args:
        filepath: Path to the CSV file.
        n: Number of samples to load.

    Returns:
        Sampled DataFrame.
    """
    loader = VaccineTweetLoader(filepath)
    return loader.load(sample_size=n)

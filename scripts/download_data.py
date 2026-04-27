#!/usr/bin/env python3
"""
Download the Kaggle Vaccine Tweets dataset.

Before running this script:
1. Install kaggle: pip install kaggle
2. Create a Kaggle account and generate an API token
3. Place the kaggle.json file in ~/.kaggle/

Usage:
    python scripts/download_data.py
"""
import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def download_dataset():
    """Download the COVID-19 Vaccine Tweets dataset from Kaggle."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("Error: kaggle package not installed.")
        print("Install with: pip install kaggle")
        sys.exit(1)

    # Check for kaggle credentials
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print("Error: Kaggle API credentials not found.")
        print(f"Please place your kaggle.json file at: {kaggle_json}")
        print("\nTo get your API credentials:")
        print("1. Go to https://www.kaggle.com/account")
        print("2. Click 'Create New API Token'")
        print("3. Move downloaded kaggle.json to ~/.kaggle/")
        print("4. Run: chmod 600 ~/.kaggle/kaggle.json")
        sys.exit(1)

    # Setup paths
    from config.settings import config
    output_path = config.RAW_DATA_PATH
    output_path.mkdir(parents=True, exist_ok=True)

    # Initialize API
    api = KaggleApi()
    api.authenticate()

    # Dataset details
    dataset_name = "gpreda/all-covid19-vaccines-tweets"

    print(f"Downloading dataset: {dataset_name}")
    print(f"Output directory: {output_path}")

    try:
        api.dataset_download_files(
            dataset_name,
            path=str(output_path),
            unzip=True
        )
        print("\nDownload complete!")

        # List downloaded files
        print("\nDownloaded files:")
        for f in output_path.iterdir():
            size_mb = f.stat().st_size / (1024 * 1024)
            print(f"  - {f.name} ({size_mb:.1f} MB)")

    except Exception as e:
        print(f"\nError downloading dataset: {e}")
        print("\nAlternatively, download manually from:")
        print("https://www.kaggle.com/datasets/gpreda/all-covid19-vaccines-tweets")
        print(f"\nPlace the CSV file in: {output_path}")
        sys.exit(1)


def verify_dataset():
    """Verify the dataset was downloaded correctly."""
    from config.settings import config

    dataset_path = config.dataset_path
    if dataset_path.exists():
        size_mb = dataset_path.stat().st_size / (1024 * 1024)
        print(f"\nDataset verified: {dataset_path}")
        print(f"Size: {size_mb:.1f} MB")

        # Quick check of contents
        import pandas as pd
        df = pd.read_csv(dataset_path, nrows=5)
        print(f"Columns: {list(df.columns)}")
        return True
    else:
        print(f"\nWarning: Expected dataset not found at {dataset_path}")
        return False


if __name__ == "__main__":
    print("=" * 60)
    print("COVID-19 Vaccine Tweets Dataset Downloader")
    print("=" * 60)

    download_dataset()
    verify_dataset()

    print("\nYou can now run the analysis pipeline:")
    print("  python scripts/run_pipeline.py")

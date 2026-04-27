#!/usr/bin/env python3
"""
Prediction interface for vaccine hesitancy classification.

This script loads a trained model and makes predictions on new text.

Usage:
    # Single prediction
    python scripts/predict.py "I'm excited to get my vaccine!"

    # Interactive mode
    python scripts/predict.py --interactive

    # From file
    python scripts/predict.py --file tweets.txt
"""
import argparse
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class VaccineHesitancyPredictor:
    """
    Predictor for vaccine hesitancy/sentiment classification.
    """

    def __init__(
        self,
        model_path: str = None,
        vectorizer_path: str = None
    ):
        """
        Initialize the predictor with trained model and vectorizer.

        Args:
            model_path: Path to the saved model file.
            vectorizer_path: Path to the saved vectorizer file.
        """
        from config.settings import config

        # Default paths
        if model_path is None:
            model_path = config.MODELS_PATH / "best_model.pkl"
        if vectorizer_path is None:
            vectorizer_path = config.MODELS_PATH / "vectorizer.pkl"

        # Load model
        from src.classifiers import HesitancyClassifier
        self.classifier = HesitancyClassifier.load(model_path)
        print(f"Loaded model: {self.classifier.model_name}")

        # Load vectorizer
        from src.feature_extractor import FeatureExtractor
        self.extractor = FeatureExtractor.load(vectorizer_path)
        print("Loaded vectorizer")

        # Initialize preprocessor and sentiment analyzer
        from src.preprocessor import TextPreprocessor
        from src.sentiment_analyzer import SentimentAnalyzer

        self.preprocessor = TextPreprocessor()
        self.sentiment_analyzer = SentimentAnalyzer(method="vader")

    def predict(self, text: str) -> dict:
        """
        Predict sentiment/hesitancy for a single text.

        Args:
            text: Input text (tweet).

        Returns:
            Dictionary with prediction results.
        """
        # Preprocess
        clean_text = self.preprocessor.clean_text(text)

        # Get VADER sentiment
        sentiment_scores = self.sentiment_analyzer.analyze_text(text)

        # Vectorize
        features = self.extractor.transform_tfidf([clean_text])

        # Predict
        prediction = self.classifier.predict(features)[0]
        probabilities = self.classifier.predict_proba(features)[0]

        # Get class labels
        if hasattr(self.classifier.label_encoder, "classes_") and len(self.classifier.label_encoder.classes_) > 0:
            classes = self.classifier.label_encoder.classes_
        else:
            classes = ["Negative", "Neutral", "Positive"]

        return {
            "original_text": text,
            "cleaned_text": clean_text,
            "prediction": prediction,
            "confidence": float(max(probabilities)),
            "class_probabilities": {
                cls: float(prob) for cls, prob in zip(classes, probabilities)
            },
            "vader_sentiment": sentiment_scores
        }

    def predict_batch(self, texts: list) -> list:
        """
        Predict sentiment for multiple texts.

        Args:
            texts: List of input texts.

        Returns:
            List of prediction dictionaries.
        """
        return [self.predict(text) for text in texts]

    def format_prediction(self, result: dict) -> str:
        """
        Format prediction result for display.

        Args:
            result: Prediction result dictionary.

        Returns:
            Formatted string.
        """
        lines = [
            "-" * 60,
            f"Text: {result['original_text'][:100]}{'...' if len(result['original_text']) > 100 else ''}",
            f"Cleaned: {result['cleaned_text'][:80]}{'...' if len(result['cleaned_text']) > 80 else ''}",
            f"",
            f"Prediction: {result['prediction']}",
            f"Confidence: {result['confidence']:.1%}",
            f"",
            "Class Probabilities:"
        ]

        for cls, prob in result["class_probabilities"].items():
            bar = "=" * int(prob * 20)
            lines.append(f"  {cls:10s}: {prob:.1%} |{bar}")

        lines.append(f"")
        lines.append(f"VADER Score: {result['vader_sentiment'].get('compound', 0):.3f}")
        lines.append("-" * 60)

        return "\n".join(lines)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Predict vaccine sentiment/hesitancy for text"
    )
    parser.add_argument(
        "text",
        nargs="*",
        help="Text to classify"
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Run in interactive mode"
    )
    parser.add_argument(
        "--file", "-f",
        type=str,
        help="File containing texts to classify (one per line)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to model file"
    )
    parser.add_argument(
        "--vectorizer",
        type=str,
        default=None,
        help="Path to vectorizer file"
    )
    return parser.parse_args()


def run_interactive(predictor: VaccineHesitancyPredictor):
    """Run interactive prediction mode."""
    print("\n" + "=" * 60)
    print("VACCINE HESITANCY PREDICTOR - Interactive Mode")
    print("=" * 60)
    print("Enter text to classify. Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            text = input("Enter text: ").strip()

            if text.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break

            if not text:
                continue

            result = predictor.predict(text)
            print(predictor.format_prediction(result))

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def main():
    """Main entry point."""
    args = parse_args()

    print("\nInitializing predictor...")
    try:
        predictor = VaccineHesitancyPredictor(
            model_path=args.model,
            vectorizer_path=args.vectorizer
        )
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("\nPlease run the pipeline first to train a model:")
        print("  python scripts/run_pipeline.py")
        sys.exit(1)

    # Interactive mode
    if args.interactive:
        run_interactive(predictor)
        return

    # File mode
    if args.file:
        with open(args.file, "r") as f:
            texts = [line.strip() for line in f if line.strip()]

        print(f"\nProcessing {len(texts)} texts from {args.file}...\n")
        for text in texts:
            result = predictor.predict(text)
            print(predictor.format_prediction(result))
        return

    # Single text mode
    if args.text:
        text = " ".join(args.text)
        result = predictor.predict(text)
        print(predictor.format_prediction(result))
        return

    # No input provided - show example
    print("\nNo text provided. Here are some examples:\n")

    sample_texts = [
        "I'm so excited to get my COVID vaccine tomorrow! #vaccinated",
        "I'm not sure about the vaccine, the side effects worry me a lot.",
        "Vaccines are dangerous and we shouldn't trust them. Wake up people!",
        "Got my booster shot today. Feeling great and protected!",
        "Still waiting to see more long-term studies before I decide."
    ]

    for text in sample_texts:
        result = predictor.predict(text)
        print(predictor.format_prediction(result))


if __name__ == "__main__":
    main()

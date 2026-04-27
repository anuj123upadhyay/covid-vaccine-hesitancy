"""
Text preprocessing pipeline for vaccine tweets.
"""
import re
import pandas as pd
from typing import Optional
from tqdm import tqdm

# NLTK imports with lazy loading
_stop_words = None
_lemmatizer = None


def _init_nltk():
    """Initialize NLTK resources lazily."""
    global _stop_words, _lemmatizer

    if _stop_words is None:
        import nltk
        try:
            from nltk.corpus import stopwords
            from nltk.stem import WordNetLemmatizer
            _stop_words = set(stopwords.words("english"))
            _lemmatizer = WordNetLemmatizer()
        except LookupError:
            print("Downloading required NLTK data...")
            nltk.download("stopwords", quiet=True)
            nltk.download("wordnet", quiet=True)
            nltk.download("punkt", quiet=True)
            from nltk.corpus import stopwords
            from nltk.stem import WordNetLemmatizer
            _stop_words = set(stopwords.words("english"))
            _lemmatizer = WordNetLemmatizer()

    return _stop_words, _lemmatizer


class TextPreprocessor:
    """
    Text preprocessing pipeline for social media text (tweets).
    Handles cleaning, normalization, and lemmatization.
    """

    def __init__(
        self,
        remove_urls: bool = True,
        remove_mentions: bool = True,
        remove_hashtag_symbol: bool = True,
        keep_hashtag_text: bool = True,
        remove_punctuation: bool = True,
        remove_numbers: bool = True,
        lowercase: bool = True,
        remove_stopwords: bool = True,
        lemmatize: bool = True,
        min_word_length: int = 2,
        custom_stopwords: Optional[set] = None
    ):
        """
        Initialize the preprocessor with configuration.

        Args:
            remove_urls: Remove http/https URLs.
            remove_mentions: Remove @username mentions.
            remove_hashtag_symbol: Remove # symbol from hashtags.
            keep_hashtag_text: Keep the text after # symbol.
            remove_punctuation: Remove punctuation marks.
            remove_numbers: Remove numeric characters.
            lowercase: Convert text to lowercase.
            remove_stopwords: Remove English stopwords.
            lemmatize: Apply lemmatization.
            min_word_length: Minimum word length to keep.
            custom_stopwords: Additional stopwords to remove.
        """
        self.remove_urls = remove_urls
        self.remove_mentions = remove_mentions
        self.remove_hashtag_symbol = remove_hashtag_symbol
        self.keep_hashtag_text = keep_hashtag_text
        self.remove_punctuation = remove_punctuation
        self.remove_numbers = remove_numbers
        self.lowercase = lowercase
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.min_word_length = min_word_length
        self.custom_stopwords = custom_stopwords or set()

        # Initialize NLTK resources if needed
        if self.remove_stopwords or self.lemmatize:
            self.stop_words, self.lemmatizer = _init_nltk()
            if self.custom_stopwords:
                self.stop_words = self.stop_words | self.custom_stopwords

    def clean_text(self, text: str) -> str:
        """
        Apply full preprocessing pipeline to a single text.

        Args:
            text: Raw text string.

        Returns:
            Cleaned and processed text.
        """
        # Convert to string and handle NaN
        text = str(text) if pd.notna(text) else ""

        # Lowercase
        if self.lowercase:
            text = text.lower()

        # Remove URLs
        if self.remove_urls:
            text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)

        # Remove mentions
        if self.remove_mentions:
            text = re.sub(r"@\w+", "", text)

        # Handle hashtags
        if self.remove_hashtag_symbol:
            if self.keep_hashtag_text:
                text = re.sub(r"#(\w+)", r"\1", text)  # Keep text, remove #
            else:
                text = re.sub(r"#\w+", "", text)  # Remove entire hashtag

        # Remove punctuation and numbers
        if self.remove_punctuation and self.remove_numbers:
            text = re.sub(r"[^a-zA-Z\s]", "", text)
        elif self.remove_punctuation:
            text = re.sub(r"[^\w\s]", "", text)
        elif self.remove_numbers:
            text = re.sub(r"\d+", "", text)

        # Remove extra whitespace
        text = " ".join(text.split())

        # Tokenize and process words
        words = text.split()

        # Apply stopword removal and lemmatization
        if self.lemmatize or self.remove_stopwords:
            processed_words = []
            for word in words:
                # Skip short words
                if len(word) < self.min_word_length:
                    continue
                # Skip stopwords
                if self.remove_stopwords and word in self.stop_words:
                    continue
                # Lemmatize
                if self.lemmatize:
                    word = self.lemmatizer.lemmatize(word)
                processed_words.append(word)
            words = processed_words
        else:
            # Just filter by length
            words = [w for w in words if len(w) >= self.min_word_length]

        return " ".join(words)

    def process_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str = "text",
        output_column: str = "clean_text",
        show_progress: bool = True
    ) -> pd.DataFrame:
        """
        Process an entire DataFrame.

        Args:
            df: Input DataFrame.
            text_column: Name of the column containing raw text.
            output_column: Name for the cleaned text column.
            show_progress: Show progress bar.

        Returns:
            DataFrame with added cleaned text column.
        """
        df = df.copy()

        if show_progress:
            tqdm.pandas(desc="Preprocessing text")
            df[output_column] = df[text_column].progress_apply(self.clean_text)
        else:
            df[output_column] = df[text_column].apply(self.clean_text)

        # Remove empty strings after preprocessing
        empty_mask = df[output_column].str.strip() == ""
        if empty_mask.any():
            print(f"Removed {empty_mask.sum()} rows with empty text after preprocessing")
            df = df[~empty_mask].reset_index(drop=True)

        return df


def preprocess_tweets(
    df: pd.DataFrame,
    text_column: str = "text"
) -> pd.DataFrame:
    """
    Convenience function to preprocess a DataFrame of tweets.

    Args:
        df: DataFrame with tweets.
        text_column: Column containing tweet text.

    Returns:
        DataFrame with 'clean_text' column added.
    """
    preprocessor = TextPreprocessor()
    return preprocessor.process_dataframe(df, text_column=text_column)

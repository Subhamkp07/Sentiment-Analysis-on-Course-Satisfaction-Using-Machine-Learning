"""
Text Preprocessing Module
=========================
Handles all text cleaning and preprocessing operations:
- Contraction expansion
- Lowercasing
- Stop-word removal
- Punctuation & digit removal
- Tokenization
- Lemmatization
"""

import re
import string
import pandas as pd
import nltk
import contractions
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)

from config import *


class TextPreprocessor:
    """
    A comprehensive text preprocessing pipeline for NLP tasks.
    """

    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        # Keep negation words as they carry sentiment
        negation_words = {'not', 'no', 'nor', 'neither', 'never', 'none',
                          'nobody', 'nothing', 'nowhere', "n't", 'cannot',
                          'hardly', 'scarcely', 'barely'}
        self.stop_words -= negation_words
        self.lemmatizer = WordNetLemmatizer()
        print("[INFO] TextPreprocessor initialized.")

    def expand_contractions(self, text):
        """Expand contractions like don't -> do not"""
        return contractions.fix(text)

    def to_lowercase(self, text):
        """Convert all characters to lowercase"""
        return text.lower()

    def remove_punctuation(self, text):
        """Remove all punctuation characters"""
        return text.translate(str.maketrans('', '', string.punctuation))

    def remove_digits(self, text):
        """Remove all numeric digits"""
        return re.sub(r'\d+', '', text)

    def remove_extra_whitespace(self, text):
        """Remove extra whitespace and strip leading/trailing spaces"""
        return ' '.join(text.split())

    def remove_stopwords(self, tokens):
        """Remove stopwords from token list"""
        return [t for t in tokens if t not in self.stop_words]

    def lemmatize_tokens(self, tokens):
        """Apply lemmatization to each token"""
        return [self.lemmatizer.lemmatize(t) for t in tokens]

    def tokenize(self, text):
        """Tokenize the text into individual words"""
        return word_tokenize(text)

    def preprocess(self, text):
        """
        Full preprocessing pipeline:
        1. Expand contractions
        2. Lowercase
        3. Remove punctuation
        4. Remove digits
        5. Remove extra whitespace
        6. Tokenize
        7. Remove stopwords
        8. Lemmatize
        9. Rejoin tokens
        """
        if not isinstance(text, str) or len(text.strip()) == 0:
            return ""

        # Step 1: Expand contractions
        if REMOVE_CONTRACTIONS:
            text = self.expand_contractions(text)

        # Step 2: Lowercase
        if LOWERCASE:
            text = self.to_lowercase(text)

        # Step 3: Remove punctuation
        if REMOVE_PUNCTUATION:
            text = self.remove_punctuation(text)

        # Step 4: Remove digits
        if REMOVE_DIGITS:
            text = self.remove_digits(text)

        # Step 5: Remove extra whitespace
        text = self.remove_extra_whitespace(text)

        # Step 6: Tokenize
        tokens = self.tokenize(text)

        # Step 7: Remove stopwords
        if REMOVE_STOPWORDS:
            tokens = self.remove_stopwords(tokens)

        # Step 8: Lemmatize
        if LEMMATIZE:
            tokens = self.lemmatize_tokens(tokens)

        # Step 9: Rejoin
        return ' '.join(tokens)


def assign_sentiment_label(rating):
    """
    Assign sentiment label based on numerical rating.
    Ratings 1-2 -> Negative
    Rating  3   -> Neutral
    Ratings 4-5 -> Positive
    """
    if rating <= NEGATIVE_THRESHOLD:
        return 'Negative'
    elif rating >= POSITIVE_THRESHOLD:
        return 'Positive'
    else:
        return 'Neutral'


def load_and_preprocess_data():
    """
    Load the raw dataset, apply preprocessing, and assign sentiment labels.
    Returns the processed DataFrame.
    """
    print("=" * 60)
    print("  STEP 1: DATA LOADING & PREPROCESSING")
    print("=" * 60)

    # Load data
    print(f"\n[INFO] Loading data from: {RAW_DATA_FILE}")
    df = pd.read_csv(RAW_DATA_FILE)
    print(f"[INFO] Dataset shape: {df.shape}")
    print(f"[INFO] Columns: {list(df.columns)}")
    print(f"\n[INFO] First 5 rows:")
    print(df.head())

    # Check for missing values
    print(f"\n[INFO] Missing values:\n{df.isnull().sum()}")

    # Drop rows with missing feedback
    df = df.dropna(subset=['feedback'])
    print(f"[INFO] Shape after dropping missing feedback: {df.shape}")

    # Assign sentiment labels based on ratings
    print("\n[INFO] Assigning sentiment labels based on ratings...")
    df['sentiment'] = df['rating'].apply(assign_sentiment_label)
    print(f"[INFO] Sentiment distribution:")
    print(df['sentiment'].value_counts())

    # Apply text preprocessing
    print("\n[INFO] Applying text preprocessing pipeline...")
    preprocessor = TextPreprocessor()
    df['processed_feedback'] = df['feedback'].apply(preprocessor.preprocess)

    # Show preprocessing examples
    print("\n[INFO] Preprocessing examples:")
    for i in range(min(3, len(df))):
        print(f"\n  Original:  {df.iloc[i]['feedback'][:80]}...")
        print(f"  Processed: {df.iloc[i]['processed_feedback'][:80]}...")

    # Save processed data
    df.to_csv(PROCESSED_DATA_FILE, index=False)
    print(f"\n[INFO] Processed data saved to: {PROCESSED_DATA_FILE}")

    return df


if __name__ == "__main__":
    df = load_and_preprocess_data()
    print("\n[SUCCESS] Preprocessing complete!")
    print(f"Total records: {len(df)}")
    print(f"Sentiment distribution:\n{df['sentiment'].value_counts()}")

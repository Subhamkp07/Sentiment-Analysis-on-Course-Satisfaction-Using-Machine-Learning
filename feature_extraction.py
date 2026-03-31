"""
Feature Extraction Module
=========================
Transforms preprocessed text data into numerical feature vectors
using Bag of Words (BoW) and TF-IDF vectorization techniques.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from config import *


class FeatureExtractor:
    """
    Handles text-to-vector conversion using BoW and TF-IDF.
    """

    def __init__(self):
        self.bow_vectorizer = CountVectorizer(
            max_features=BOW_MAX_FEATURES,
            ngram_range=BOW_NGRAM_RANGE
        )
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=TFIDF_MAX_FEATURES,
            ngram_range=TFIDF_NGRAM_RANGE,
            sublinear_tf=True
        )
        print("[INFO] FeatureExtractor initialized (BoW + TF-IDF).")

    def extract_bow(self, texts, fit=True):
        """
        Extract Bag of Words features.

        Parameters:
            texts: Series/list of preprocessed text
            fit: Whether to fit the vectorizer (True for training, False for test)

        Returns:
            Sparse matrix of BoW features
        """
        if fit:
            features = self.bow_vectorizer.fit_transform(texts)
            # Save the vectorizer
            joblib.dump(self.bow_vectorizer,
                       os.path.join(MODELS_DIR, 'bow_vectorizer.pkl'))
        else:
            features = self.bow_vectorizer.transform(texts)

        print(f"[INFO] BoW features shape: {features.shape}")
        return features

    def extract_tfidf(self, texts, fit=True):
        """
        Extract TF-IDF features.

        Parameters:
            texts: Series/list of preprocessed text
            fit: Whether to fit the vectorizer (True for training, False for test)

        Returns:
            Sparse matrix of TF-IDF features
        """
        if fit:
            features = self.tfidf_vectorizer.fit_transform(texts)
            # Save the vectorizer
            joblib.dump(self.tfidf_vectorizer,
                       os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl'))
        else:
            features = self.tfidf_vectorizer.transform(texts)

        print(f"[INFO] TF-IDF features shape: {features.shape}")
        return features

    def get_top_features(self, vectorizer_type='tfidf', n=20):
        """
        Get top N features (words) based on average importance.

        Parameters:
            vectorizer_type: 'tfidf' or 'bow'
            n: Number of top features to return

        Returns:
            List of top feature names
        """
        if vectorizer_type == 'tfidf':
            feature_names = self.tfidf_vectorizer.get_feature_names_out()
        else:
            feature_names = self.bow_vectorizer.get_feature_names_out()

        return feature_names[:n]

    def get_feature_names(self, vectorizer_type='tfidf'):
        """Return all feature names from the specified vectorizer."""
        if vectorizer_type == 'tfidf':
            return self.tfidf_vectorizer.get_feature_names_out()
        else:
            return self.bow_vectorizer.get_feature_names_out()


def extract_features(df, text_column='processed_feedback'):
    """
    Main function to extract both BoW and TF-IDF features.

    Returns:
        bow_features, tfidf_features, labels, feature_extractor
    """
    print("\n" + "=" * 60)
    print("  STEP 3: FEATURE EXTRACTION (BoW + TF-IDF)")
    print("=" * 60)

    # Handle any remaining NaN values
    df[text_column] = df[text_column].fillna('')

    texts = df[text_column]
    labels = df['sentiment']

    extractor = FeatureExtractor()

    # Extract BoW features
    print("\n[INFO] Extracting Bag of Words features...")
    bow_features = extractor.extract_bow(texts)

    # Extract TF-IDF features
    print("[INFO] Extracting TF-IDF features...")
    tfidf_features = extractor.extract_tfidf(texts)

    # Print top features
    print(f"\n[INFO] Top 20 TF-IDF features:")
    top_features = extractor.get_top_features('tfidf', 20)
    print(f"  {list(top_features)}")

    print(f"\n[INFO] Vocabulary size (BoW): {len(extractor.bow_vectorizer.vocabulary_)}")
    print(f"[INFO] Vocabulary size (TF-IDF): {len(extractor.tfidf_vectorizer.vocabulary_)}")

    return bow_features, tfidf_features, labels, extractor


if __name__ == "__main__":
    df = pd.read_csv(PROCESSED_DATA_FILE)
    bow_feat, tfidf_feat, labels, extractor = extract_features(df)
    print("\n[SUCCESS] Feature extraction complete!")
    print(f"  BoW feature matrix: {bow_feat.shape}")
    print(f"  TF-IDF feature matrix: {tfidf_feat.shape}")
    print(f"  Label distribution: {labels.value_counts().to_dict()}")

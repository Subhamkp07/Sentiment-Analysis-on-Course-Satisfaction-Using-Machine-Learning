"""
Lexicon-Based Sentiment Analysis Module
========================================
Applies TextBlob and VADER sentiment analysis techniques
to obtain polarity scores before ML classification.
"""

import pandas as pd
import numpy as np
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config import *


class LexiconSentimentAnalyzer:
    """
    Performs lexicon-based sentiment analysis using TextBlob and VADER.
    """

    def __init__(self):
        self.vader_analyzer = SentimentIntensityAnalyzer()
        print("[INFO] LexiconSentimentAnalyzer initialized (TextBlob + VADER).")

    # ----------------------------------------------------------------
    # TextBlob Analysis
    # ----------------------------------------------------------------
    def textblob_polarity(self, text):
        """Returns TextBlob polarity score (-1 to 1)"""
        return TextBlob(str(text)).sentiment.polarity

    def textblob_subjectivity(self, text):
        """Returns TextBlob subjectivity score (0 to 1)"""
        return TextBlob(str(text)).sentiment.subjectivity

    def textblob_label(self, polarity):
        """Convert TextBlob polarity to sentiment label"""
        if polarity > 0.1:
            return 'Positive'
        elif polarity < -0.1:
            return 'Negative'
        else:
            return 'Neutral'

    # ----------------------------------------------------------------
    # VADER Analysis
    # ----------------------------------------------------------------
    def vader_scores(self, text):
        """Returns VADER compound, positive, negative, neutral scores"""
        return self.vader_analyzer.polarity_scores(str(text))

    def vader_compound(self, text):
        """Returns VADER compound score (-1 to 1)"""
        return self.vader_analyzer.polarity_scores(str(text))['compound']

    def vader_label(self, compound):
        """Convert VADER compound score to sentiment label"""
        if compound >= 0.05:
            return 'Positive'
        elif compound <= -0.05:
            return 'Negative'
        else:
            return 'Neutral'

    # ----------------------------------------------------------------
    # Full Analysis Pipeline
    # ----------------------------------------------------------------
    def analyze(self, df, text_column='feedback'):
        """
        Perform full lexicon-based sentiment analysis on a DataFrame.

        Parameters:
            df: DataFrame with text data
            text_column: Name of the column containing text

        Returns:
            DataFrame with added sentiment scores and labels
        """
        print("\n" + "=" * 60)
        print("  STEP 2: LEXICON-BASED SENTIMENT ANALYSIS")
        print("=" * 60)

        # TextBlob Analysis
        print("\n[INFO] Performing TextBlob sentiment analysis...")
        df['textblob_polarity'] = df[text_column].apply(self.textblob_polarity)
        df['textblob_subjectivity'] = df[text_column].apply(self.textblob_subjectivity)
        df['textblob_sentiment'] = df['textblob_polarity'].apply(self.textblob_label)

        # VADER Analysis
        print("[INFO] Performing VADER sentiment analysis...")
        df['vader_compound'] = df[text_column].apply(self.vader_compound)
        vader_full = df[text_column].apply(lambda x: self.vader_scores(x))
        df['vader_positive'] = vader_full.apply(lambda x: x['pos'])
        df['vader_negative'] = vader_full.apply(lambda x: x['neg'])
        df['vader_neutral'] = vader_full.apply(lambda x: x['neu'])
        df['vader_sentiment'] = df['vader_compound'].apply(self.vader_label)

        # Print results
        print("\n" + "-" * 40)
        print("TextBlob Sentiment Distribution:")
        print(df['textblob_sentiment'].value_counts())
        print(f"\nAverage TextBlob Polarity: {df['textblob_polarity'].mean():.4f}")
        print(f"Average TextBlob Subjectivity: {df['textblob_subjectivity'].mean():.4f}")

        print("\n" + "-" * 40)
        print("VADER Sentiment Distribution:")
        print(df['vader_sentiment'].value_counts())
        print(f"\nAverage VADER Compound: {df['vader_compound'].mean():.4f}")

        # Comparison with actual labels
        if 'sentiment' in df.columns:
            print("\n" + "-" * 40)
            print("Accuracy Comparison with Actual Labels:")

            textblob_acc = (df['textblob_sentiment'] == df['sentiment']).mean()
            vader_acc = (df['vader_sentiment'] == df['sentiment']).mean()

            print(f"  TextBlob Accuracy: {textblob_acc:.4f} ({textblob_acc*100:.1f}%)")
            print(f"  VADER Accuracy:    {vader_acc:.4f} ({vader_acc*100:.1f}%)")

        return df


if __name__ == "__main__":
    # Load processed data
    df = pd.read_csv(PROCESSED_DATA_FILE)
    analyzer = LexiconSentimentAnalyzer()
    df = analyzer.analyze(df)
    df.to_csv(PROCESSED_DATA_FILE, index=False)
    print("\n[SUCCESS] Lexicon-based sentiment analysis complete!")

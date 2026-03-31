"""
Configuration file for Sentiment Analysis on Course Satisfaction
Contains all project-wide settings and parameters.
"""

import os

# ============================================================
# DIRECTORY PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")

# Create directories if they don't exist
for d in [DATA_DIR, OUTPUT_DIR, MODELS_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# DATA SETTINGS
# ============================================================
RAW_DATA_FILE = os.path.join(DATA_DIR, "student_feedback.csv")
PROCESSED_DATA_FILE = os.path.join(DATA_DIR, "processed_feedback.csv")

# ============================================================
# TEXT PREPROCESSING SETTINGS
# ============================================================
REMOVE_CONTRACTIONS = True
LOWERCASE = True
REMOVE_STOPWORDS = True
REMOVE_PUNCTUATION = True
REMOVE_DIGITS = True
LEMMATIZE = True

# ============================================================
# FEATURE EXTRACTION SETTINGS
# ============================================================
TFIDF_MAX_FEATURES = 5000
TFIDF_NGRAM_RANGE = (1, 2)   # Unigrams and bigrams
BOW_MAX_FEATURES = 5000
BOW_NGRAM_RANGE = (1, 2)

# ============================================================
# MODEL TRAINING SETTINGS
# ============================================================
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5

# ============================================================
# SENTIMENT THRESHOLDS (for rating-based labeling)
# ============================================================
# Ratings 1-2 -> Negative, 3 -> Neutral, 4-5 -> Positive
NEGATIVE_THRESHOLD = 2
POSITIVE_THRESHOLD = 4

# ============================================================
# MODEL HYPERPARAMETERS
# ============================================================
SVM_PARAMS = {
    'C': 1.0,
    'kernel': 'linear',
    'random_state': RANDOM_STATE
}

RANDOM_FOREST_PARAMS = {
    'n_estimators': 200,
    'max_depth': None,
    'random_state': RANDOM_STATE,
    'n_jobs': -1
}

ADABOOST_PARAMS = {
    'n_estimators': 100,
    'learning_rate': 0.5,
    'random_state': RANDOM_STATE
}

XGBOOST_PARAMS = {
    'n_estimators': 200,
    'max_depth': 6,
    'learning_rate': 0.1,
    'random_state': RANDOM_STATE,
    'use_label_encoder': False,
    'eval_metric': 'mlogloss'
}

"""
Machine Learning Model Training & Evaluation Module
=====================================================
Trains multiple ML classifiers on the extracted features and
evaluates their performance:
- Naive Bayes (Multinomial)
- Support Vector Machine (SVM)
- Random Forest
- AdaBoost
- XGBoost
"""

import os
import time
import warnings
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from config import *

warnings.filterwarnings('ignore')


class ModelTrainer:
    """
    Trains and evaluates multiple ML classifiers for sentiment analysis.
    """

    def __init__(self):
        self.models = {}
        self.results = {}
        self.label_encoder = LabelEncoder()
        self._initialize_models()
        print("[INFO] ModelTrainer initialized with 5 classifiers.")

    def _initialize_models(self):
        """Initialize all ML classifiers with configured hyperparameters."""
        self.models = {
            'Naive Bayes': MultinomialNB(),
            'SVM': SVC(**SVM_PARAMS, probability=True),
            'Random Forest': RandomForestClassifier(**RANDOM_FOREST_PARAMS),
            'AdaBoost': AdaBoostClassifier(**ADABOOST_PARAMS),
            'XGBoost': XGBClassifier(**XGBOOST_PARAMS)
        }

    def prepare_data(self, features, labels):
        """
        Split data into training and testing sets.

        Returns:
            X_train, X_test, y_train, y_test
        """
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(labels)

        # Save label encoder
        joblib.dump(self.label_encoder,
                   os.path.join(MODELS_DIR, 'label_encoder.pkl'))

        X_train, X_test, y_train, y_test = train_test_split(
            features, y_encoded,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y_encoded
        )

        print(f"\n[INFO] Data split:")
        print(f"  Training set: {X_train.shape[0]} samples")
        print(f"  Testing set:  {X_test.shape[0]} samples")
        print(f"  Label classes: {list(self.label_encoder.classes_)}")

        return X_train, X_test, y_train, y_test

    def train_and_evaluate(self, X_train, X_test, y_train, y_test,
                           feature_type='TF-IDF'):
        """
        Train all models and evaluate their performance.

        Parameters:
            X_train, X_test: Feature matrices
            y_train, y_test: Label arrays
            feature_type: Name of feature extraction method used

        Returns:
            Dictionary of results for each model
        """
        print(f"\n{'=' * 60}")
        print(f"  STEP 4: MODEL TRAINING & EVALUATION ({feature_type})")
        print(f"{'=' * 60}")

        results = {}

        for name, model in self.models.items():
            print(f"\n{'─' * 50}")
            print(f"  Training: {name}")
            print(f"{'─' * 50}")

            # Train
            start_time = time.time()
            model.fit(X_train, y_train)
            train_time = time.time() - start_time

            # Predict
            y_pred = model.predict(X_test)

            # Cross-validation
            cv_scores = cross_val_score(
                model, X_train, y_train,
                cv=CV_FOLDS, scoring='accuracy'
            )

            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            conf_matrix = confusion_matrix(y_test, y_pred)
            class_report = classification_report(
                y_test, y_pred,
                target_names=self.label_encoder.classes_,
                zero_division=0
            )

            # Store results
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'confusion_matrix': conf_matrix,
                'classification_report': class_report,
                'training_time': train_time,
                'y_pred': y_pred,
                'feature_type': feature_type
            }

            # Print results
            print(f"  Accuracy:      {accuracy:.4f} ({accuracy*100:.1f}%)")
            print(f"  Precision:     {precision:.4f}")
            print(f"  Recall:        {recall:.4f}")
            print(f"  F1-Score:      {f1:.4f}")
            print(f"  CV Accuracy:   {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
            print(f"  Training Time: {train_time:.3f}s")
            print(f"\n  Confusion Matrix:\n{conf_matrix}")
            print(f"\n  Classification Report:\n{class_report}")

            # Save model
            model_path = os.path.join(
                MODELS_DIR, f'{name.lower().replace(" ", "_")}_{feature_type.lower()}.pkl'
            )
            joblib.dump(model, model_path)
            print(f"  Model saved to: {model_path}")

        self.results[feature_type] = results
        return results

    def get_comparison_table(self):
        """
        Generate a comparison DataFrame of all model performances.

        Returns:
            DataFrame with performance metrics for all models
        """
        rows = []
        for feature_type, models in self.results.items():
            for name, metrics in models.items():
                rows.append({
                    'Model': name,
                    'Feature Type': feature_type,
                    'Accuracy': metrics['accuracy'],
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'F1-Score': metrics['f1_score'],
                    'CV Mean': metrics['cv_mean'],
                    'CV Std': metrics['cv_std'],
                    'Training Time (s)': metrics['training_time']
                })

        comparison_df = pd.DataFrame(rows)
        comparison_df = comparison_df.sort_values('F1-Score', ascending=False)
        return comparison_df

    def get_best_model(self):
        """
        Identify and return the best performing model.

        Returns:
            Tuple of (model_name, feature_type, metrics)
        """
        best_f1 = 0
        best_info = None

        for feature_type, models in self.results.items():
            for name, metrics in models.items():
                if metrics['f1_score'] > best_f1:
                    best_f1 = metrics['f1_score']
                    best_info = (name, feature_type, metrics)

        return best_info


if __name__ == "__main__":
    from feature_extraction import extract_features

    df = pd.read_csv(PROCESSED_DATA_FILE)
    bow_feat, tfidf_feat, labels, extractor = extract_features(df)

    trainer = ModelTrainer()

    # Train with TF-IDF features
    X_train, X_test, y_train, y_test = trainer.prepare_data(tfidf_feat, labels)
    tfidf_results = trainer.train_and_evaluate(
        X_train, X_test, y_train, y_test, 'TF-IDF'
    )

    # Train with BoW features
    trainer._initialize_models()  # Re-initialize for fresh training
    X_train, X_test, y_train, y_test = trainer.prepare_data(bow_feat, labels)
    bow_results = trainer.train_and_evaluate(
        X_train, X_test, y_train, y_test, 'BoW'
    )

    # Print comparison
    comparison = trainer.get_comparison_table()
    print("\n" + "=" * 80)
    print("  MODEL COMPARISON SUMMARY")
    print("=" * 80)
    print(comparison.to_string(index=False))

    # Best model
    best = trainer.get_best_model()
    if best:
        print(f"\n🏆 Best Model: {best[0]} with {best[1]} features")
        print(f"   F1-Score: {best[2]['f1_score']:.4f}")

"""
=================================================================
  SENTIMENT ANALYSIS ON COURSE SATISFACTION USING MACHINE LEARNING
=================================================================
  Main Pipeline Script
  
  This script orchestrates the entire sentiment analysis workflow:
  1. Data Loading & Preprocessing
  2. Lexicon-Based Sentiment Analysis (TextBlob + VADER)
  3. Feature Extraction (BoW + TF-IDF)
  4. ML Model Training & Evaluation
  5. Visualization Generation
  6. Results Summary & Insights
=================================================================
"""

import os
import sys
import time
import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings('ignore')

# Project modules
from config import *
from preprocessing import load_and_preprocess_data
from sentiment_analysis import LexiconSentimentAnalyzer
from feature_extraction import extract_features
from model_training import ModelTrainer
from visualizations import generate_all_plots


def print_banner():
    """Print the project banner."""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║   SENTIMENT ANALYSIS ON COURSE SATISFACTION                  ║
    ║   USING MACHINE LEARNING                                     ║
    ║                                                              ║
    ║   NLP + TextBlob + VADER + ML Classifiers                    ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def generate_insights(df, comparison_df, best_model_info):
    """
    Generate actionable insights from the analysis.
    """
    print("\n" + "=" * 60)
    print("  STEP 6: INSIGHTS & RECOMMENDATIONS")
    print("=" * 60)

    # Overall satisfaction
    total = len(df)
    positive = len(df[df['sentiment'] == 'Positive'])
    negative = len(df[df['sentiment'] == 'Negative'])
    neutral = len(df[df['sentiment'] == 'Neutral'])

    print(f"\n📊 OVERALL COURSE SATISFACTION:")
    print(f"   Total Feedback: {total}")
    print(f"   ✅ Positive: {positive} ({positive/total*100:.1f}%)")
    print(f"   ⚠️  Neutral:  {neutral} ({neutral/total*100:.1f}%)")
    print(f"   ❌ Negative: {negative} ({negative/total*100:.1f}%)")

    # Course-wise analysis
    print(f"\n📚 COURSE-WISE SATISFACTION:")
    course_stats = df.groupby('course_name').agg(
        avg_rating=('rating', 'mean'),
        total_reviews=('review_id', 'count'),
        positive_pct=('sentiment', lambda x: (x == 'Positive').mean() * 100),
        negative_pct=('sentiment', lambda x: (x == 'Negative').mean() * 100)
    ).round(2)

    for course, stats in course_stats.iterrows():
        emoji = "🟢" if stats['avg_rating'] >= 3.5 else "🟡" if stats['avg_rating'] >= 2.5 else "🔴"
        print(f"   {emoji} {course}: Avg Rating {stats['avg_rating']:.2f} "
              f"| {stats['positive_pct']:.0f}% positive "
              f"| {stats['negative_pct']:.0f}% negative "
              f"| {int(stats['total_reviews'])} reviews")

    # Best performing model
    if best_model_info:
        name, feat_type, metrics = best_model_info
        print(f"\n🏆 BEST PERFORMING MODEL:")
        print(f"   Model:     {name}")
        print(f"   Features:  {feat_type}")
        print(f"   Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.1f}%)")
        print(f"   F1-Score:  {metrics['f1_score']:.4f}")
        print(f"   Precision: {metrics['precision']:.4f}")
        print(f"   Recall:    {metrics['recall']:.4f}")

    # Key findings
    print(f"\n💡 KEY FINDINGS:")
    avg_rating = df['rating'].mean()
    print(f"   • Average course rating: {avg_rating:.2f}/5.0")

    if avg_rating >= 3.5:
        print(f"   • Overall student satisfaction is HIGH")
    elif avg_rating >= 2.5:
        print(f"   • Overall student satisfaction is MODERATE")
    else:
        print(f"   • Overall student satisfaction is LOW")

    best_course = course_stats['avg_rating'].idxmax()
    worst_course = course_stats['avg_rating'].idxmin()
    print(f"   • Highest-rated course: {best_course} ({course_stats.loc[best_course, 'avg_rating']:.2f})")
    print(f"   • Lowest-rated course: {worst_course} ({course_stats.loc[worst_course, 'avg_rating']:.2f})")

    # Recommendations
    print(f"\n📋 RECOMMENDATIONS:")
    print(f"   1. Focus on improving courses with high negative feedback percentages")
    print(f"   2. Study the teaching practices of top-rated courses for best practices")
    print(f"   3. Use the trained {best_model_info[0] if best_model_info else 'ML'} model "
          f"for automated ongoing sentiment monitoring")
    print(f"   4. Address common negative themes identified in word clouds")
    print(f"   5. Implement regular feedback cycles to track satisfaction trends")

    return course_stats


def save_results(df, comparison_df, course_stats):
    """Save all results to CSV files."""
    print(f"\n[INFO] Saving results...")

    # Save comparison table
    comparison_path = os.path.join(OUTPUT_DIR, 'model_comparison.csv')
    comparison_df.to_csv(comparison_path, index=False)
    print(f"  Saved: {comparison_path}")

    # Save course statistics
    course_stats_path = os.path.join(OUTPUT_DIR, 'course_statistics.csv')
    course_stats.to_csv(course_stats_path)
    print(f"  Saved: {course_stats_path}")

    # Save processed data with all scores
    final_data_path = os.path.join(OUTPUT_DIR, 'final_analysis_data.csv')
    df.to_csv(final_data_path, index=False)
    print(f"  Saved: {final_data_path}")


def main():
    """Main pipeline execution."""
    print_banner()
    start_time = time.time()

    # ─────────────────────────────────────────
    # STEP 1: Data Loading & Preprocessing
    # ─────────────────────────────────────────
    df = load_and_preprocess_data()

    # ─────────────────────────────────────────
    # STEP 2: Lexicon-Based Sentiment Analysis
    # ─────────────────────────────────────────
    lexicon_analyzer = LexiconSentimentAnalyzer()
    df = lexicon_analyzer.analyze(df, text_column='feedback')

    # ─────────────────────────────────────────
    # STEP 3: Feature Extraction
    # ─────────────────────────────────────────
    bow_features, tfidf_features, labels, feature_extractor = extract_features(df)

    # ─────────────────────────────────────────
    # STEP 4: Model Training & Evaluation
    # ─────────────────────────────────────────
    trainer = ModelTrainer()

    # Train with TF-IDF features
    X_train_tfidf, X_test_tfidf, y_train, y_test = trainer.prepare_data(
        tfidf_features, labels
    )
    tfidf_results = trainer.train_and_evaluate(
        X_train_tfidf, X_test_tfidf, y_train, y_test, 'TF-IDF'
    )

    # Re-initialize models for BoW training
    trainer._initialize_models()
    X_train_bow, X_test_bow, y_train_bow, y_test_bow = trainer.prepare_data(
        bow_features, labels
    )
    bow_results = trainer.train_and_evaluate(
        X_train_bow, X_test_bow, y_train_bow, y_test_bow, 'BoW'
    )

    # Get comparison table
    comparison_df = trainer.get_comparison_table()
    best_model_info = trainer.get_best_model()

    # ─────────────────────────────────────────
    # STEP 5: Visualizations
    # ─────────────────────────────────────────
    generate_all_plots(
        df=df,
        comparison_df=comparison_df,
        results_dict=trainer.results,
        label_classes=trainer.label_encoder.classes_
    )

    # ─────────────────────────────────────────
    # STEP 6: Insights & Results
    # ─────────────────────────────────────────
    course_stats = generate_insights(df, comparison_df, best_model_info)

    # Save all results
    save_results(df, comparison_df, course_stats)

    # Print comparison table
    print(f"\n{'=' * 80}")
    print("  FINAL MODEL COMPARISON TABLE")
    print(f"{'=' * 80}")
    print(comparison_df.to_string(index=False))

    # Execution summary
    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"  ✅ PIPELINE COMPLETED SUCCESSFULLY")
    print(f"  ⏱️  Total execution time: {elapsed:.2f} seconds")
    print(f"  📁 Output directory: {OUTPUT_DIR}")
    print(f"  📊 Plots directory: {PLOTS_DIR}")
    print(f"  🔧 Models directory: {MODELS_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()

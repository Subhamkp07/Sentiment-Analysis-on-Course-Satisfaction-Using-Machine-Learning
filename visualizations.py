"""
Visualization Module
====================
Creates comprehensive visualizations for the sentiment analysis project:
- Sentiment distribution charts
- Word clouds per sentiment
- Model performance comparisons
- Confusion matrices
- Lexicon score distributions
- Feature importance plots
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

from config import *

warnings.filterwarnings('ignore')

# Set global style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("viridis")

COLORS = {
    'Positive': '#2ecc71',
    'Neutral': '#f39c12',
    'Negative': '#e74c3c'
}


def plot_sentiment_distribution(df, save=True):
    """Plot the distribution of sentiments in the dataset."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Bar chart
    sentiment_counts = df['sentiment'].value_counts()
    colors = [COLORS.get(s, '#3498db') for s in sentiment_counts.index]
    axes[0].bar(sentiment_counts.index, sentiment_counts.values, color=colors,
                edgecolor='white', linewidth=1.5)
    axes[0].set_title('Sentiment Distribution', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Sentiment', fontsize=12)
    axes[0].set_ylabel('Count', fontsize=12)

    for i, (idx, val) in enumerate(zip(sentiment_counts.index, sentiment_counts.values)):
        axes[0].text(i, val + 0.5, str(val), ha='center', va='bottom',
                    fontweight='bold', fontsize=12)

    # Pie chart
    axes[1].pie(sentiment_counts.values, labels=sentiment_counts.index,
                colors=colors, autopct='%1.1f%%', startangle=140,
                textprops={'fontsize': 12}, explode=[0.03]*len(sentiment_counts))
    axes[1].set_title('Sentiment Proportion', fontsize=14, fontweight='bold')

    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(PLOTS_DIR, 'sentiment_distribution.png'),
                   dpi=150, bbox_inches='tight')
    plt.close()
    print("[INFO] Saved: sentiment_distribution.png")


def plot_rating_distribution(df, save=True):
    """Plot the distribution of ratings."""
    fig, ax = plt.subplots(figsize=(10, 6))

    rating_counts = df['rating'].value_counts().sort_index()
    colors = ['#e74c3c', '#e67e22', '#f39c12', '#27ae60', '#2ecc71']
    ax.bar(rating_counts.index, rating_counts.values, color=colors,
           edgecolor='white', linewidth=1.5)
    ax.set_title('Rating Distribution', fontsize=14, fontweight='bold')
    ax.set_xlabel('Rating', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_xticks(range(1, 6))

    for i, val in zip(rating_counts.index, rating_counts.values):
        ax.text(i, val + 0.3, str(val), ha='center', va='bottom',
               fontweight='bold', fontsize=12)

    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(PLOTS_DIR, 'rating_distribution.png'),
                   dpi=150, bbox_inches='tight')
    plt.close()
    print("[INFO] Saved: rating_distribution.png")


def plot_wordclouds(df, text_column='processed_feedback', save=True):
    """Generate word clouds for each sentiment category."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    sentiments = ['Positive', 'Neutral', 'Negative']

    for ax, sentiment in zip(axes, sentiments):
        text = ' '.join(df[df['sentiment'] == sentiment][text_column].dropna().tolist())
        if text.strip():
            wc = WordCloud(
                width=800, height=400,
                background_color='white',
                colormap='viridis' if sentiment == 'Positive' else (
                    'coolwarm' if sentiment == 'Neutral' else 'Reds'
                ),
                max_words=100,
                contour_width=2,
                contour_color='steelblue'
            ).generate(text)
            ax.imshow(wc, interpolation='bilinear')
        ax.set_title(f'{sentiment} Reviews', fontsize=14, fontweight='bold',
                    color=COLORS[sentiment])
        ax.axis('off')

    plt.suptitle('Word Clouds by Sentiment', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(PLOTS_DIR, 'wordclouds.png'),
                   dpi=150, bbox_inches='tight')
    plt.close()
    print("[INFO] Saved: wordclouds.png")


def plot_lexicon_scores(df, save=True):
    """Plot TextBlob and VADER score distributions."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # TextBlob Polarity Distribution
    for sentiment in ['Positive', 'Neutral', 'Negative']:
        subset = df[df['sentiment'] == sentiment]['textblob_polarity']
        axes[0, 0].hist(subset, bins=20, alpha=0.6, label=sentiment,
                       color=COLORS[sentiment], edgecolor='white')
    axes[0, 0].set_title('TextBlob Polarity Distribution', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Polarity')
    axes[0, 0].legend()

    # VADER Compound Distribution
    for sentiment in ['Positive', 'Neutral', 'Negative']:
        subset = df[df['sentiment'] == sentiment]['vader_compound']
        axes[0, 1].hist(subset, bins=20, alpha=0.6, label=sentiment,
                       color=COLORS[sentiment], edgecolor='white')
    axes[0, 1].set_title('VADER Compound Score Distribution', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Compound Score')
    axes[0, 1].legend()

    # TextBlob vs VADER scatter
    scatter_colors = [COLORS.get(s, '#3498db') for s in df['sentiment']]
    axes[1, 0].scatter(df['textblob_polarity'], df['vader_compound'],
                       c=scatter_colors, alpha=0.6, edgecolors='white', s=50)
    axes[1, 0].set_title('TextBlob vs VADER Scores', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('TextBlob Polarity')
    axes[1, 0].set_ylabel('VADER Compound')

    # Subjectivity distribution
    for sentiment in ['Positive', 'Neutral', 'Negative']:
        subset = df[df['sentiment'] == sentiment]['textblob_subjectivity']
        axes[1, 1].hist(subset, bins=20, alpha=0.6, label=sentiment,
                       color=COLORS[sentiment], edgecolor='white')
    axes[1, 1].set_title('TextBlob Subjectivity Distribution', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Subjectivity')
    axes[1, 1].legend()

    plt.suptitle('Lexicon-Based Sentiment Scores', fontsize=16, fontweight='bold')
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(PLOTS_DIR, 'lexicon_scores.png'),
                   dpi=150, bbox_inches='tight')
    plt.close()
    print("[INFO] Saved: lexicon_scores.png")


def plot_model_comparison(comparison_df, save=True):
    """Plot model performance comparison chart."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # Group by feature type
    for idx, feature_type in enumerate(comparison_df['Feature Type'].unique()):
        subset = comparison_df[comparison_df['Feature Type'] == feature_type]
        x = np.arange(len(subset))
        width = 0.2

        axes[idx].bar(x - 1.5*width, subset['Accuracy'], width, label='Accuracy',
                     color='#3498db', edgecolor='white')
        axes[idx].bar(x - 0.5*width, subset['Precision'], width, label='Precision',
                     color='#2ecc71', edgecolor='white')
        axes[idx].bar(x + 0.5*width, subset['Recall'], width, label='Recall',
                     color='#e74c3c', edgecolor='white')
        axes[idx].bar(x + 1.5*width, subset['F1-Score'], width, label='F1-Score',
                     color='#9b59b6', edgecolor='white')

        axes[idx].set_title(f'Model Performance ({feature_type})',
                           fontsize=14, fontweight='bold')
        axes[idx].set_xticks(x)
        axes[idx].set_xticklabels(subset['Model'], rotation=30, ha='right')
        axes[idx].set_ylim(0, 1.05)
        axes[idx].legend(loc='lower right')
        axes[idx].set_ylabel('Score')

    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(PLOTS_DIR, 'model_comparison.png'),
                   dpi=150, bbox_inches='tight')
    plt.close()
    print("[INFO] Saved: model_comparison.png")


def plot_confusion_matrices(results, label_classes, feature_type='TF-IDF', save=True):
    """Plot confusion matrices for all models."""
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 5))

    if n_models == 1:
        axes = [axes]

    for ax, (name, metrics) in zip(axes, results.items()):
        cm = metrics['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=label_classes, yticklabels=label_classes,
                   linewidths=0.5, linecolor='white')
        ax.set_title(f'{name}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')

    plt.suptitle(f'Confusion Matrices ({feature_type})',
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(PLOTS_DIR, f'confusion_matrices_{feature_type.lower()}.png'),
                   dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Saved: confusion_matrices_{feature_type.lower()}.png")


def plot_cv_scores(comparison_df, save=True):
    """Plot cross-validation scores comparison."""
    fig, ax = plt.subplots(figsize=(12, 6))

    models = comparison_df['Model'] + ' (' + comparison_df['Feature Type'] + ')'
    x = np.arange(len(models))

    ax.barh(x, comparison_df['CV Mean'], xerr=comparison_df['CV Std'],
            color='#3498db', alpha=0.8, edgecolor='white', capsize=4)
    ax.set_yticks(x)
    ax.set_yticklabels(models)
    ax.set_xlabel('Cross-Validation Accuracy', fontsize=12)
    ax.set_title('Cross-Validation Scores (with Std Dev)',
                fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1.05)

    # Add values
    for i, (mean, std) in enumerate(zip(comparison_df['CV Mean'], comparison_df['CV Std'])):
        ax.text(mean + std + 0.01, i, f'{mean:.3f}±{std:.3f}',
               va='center', fontsize=10)

    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(PLOTS_DIR, 'cv_scores.png'),
                   dpi=150, bbox_inches='tight')
    plt.close()
    print("[INFO] Saved: cv_scores.png")


def plot_course_sentiment(df, save=True):
    """Plot sentiment distribution per course."""
    fig, ax = plt.subplots(figsize=(12, 6))

    course_sentiment = df.groupby(['course_name', 'sentiment']).size().unstack(fill_value=0)
    course_sentiment = course_sentiment[['Positive', 'Neutral', 'Negative']]

    course_sentiment.plot(kind='bar', ax=ax,
                         color=[COLORS['Positive'], COLORS['Neutral'], COLORS['Negative']],
                         edgecolor='white', linewidth=1)

    ax.set_title('Sentiment Distribution by Course', fontsize=14, fontweight='bold')
    ax.set_xlabel('Course Name', fontsize=12)
    ax.set_ylabel('Number of Reviews', fontsize=12)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
    ax.legend(title='Sentiment')

    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(PLOTS_DIR, 'course_sentiment.png'),
                   dpi=150, bbox_inches='tight')
    plt.close()
    print("[INFO] Saved: course_sentiment.png")


def plot_feedback_length(df, save=True):
    """Plot feedback length distribution by sentiment."""
    df['feedback_length'] = df['feedback'].apply(lambda x: len(str(x).split()))

    fig, ax = plt.subplots(figsize=(10, 6))

    for sentiment in ['Positive', 'Neutral', 'Negative']:
        subset = df[df['sentiment'] == sentiment]['feedback_length']
        ax.hist(subset, bins=20, alpha=0.6, label=sentiment,
               color=COLORS[sentiment], edgecolor='white')

    ax.set_title('Feedback Length Distribution by Sentiment',
                fontsize=14, fontweight='bold')
    ax.set_xlabel('Number of Words', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.legend()

    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(PLOTS_DIR, 'feedback_length.png'),
                   dpi=150, bbox_inches='tight')
    plt.close()
    print("[INFO] Saved: feedback_length.png")


def generate_all_plots(df, comparison_df=None, results_dict=None, label_classes=None):
    """Generate all visualization plots."""
    print("\n" + "=" * 60)
    print("  STEP 5: GENERATING VISUALIZATIONS")
    print("=" * 60)

    # Data exploration plots
    plot_sentiment_distribution(df)
    plot_rating_distribution(df)
    plot_wordclouds(df)
    plot_course_sentiment(df)
    plot_feedback_length(df)

    # Lexicon score plots (if available)
    if 'textblob_polarity' in df.columns:
        plot_lexicon_scores(df)

    # Model performance plots (if available)
    if comparison_df is not None:
        plot_model_comparison(comparison_df)
        plot_cv_scores(comparison_df)

    if results_dict is not None and label_classes is not None:
        for feature_type, results in results_dict.items():
            plot_confusion_matrices(results, label_classes, feature_type)

    print(f"\n[INFO] All plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    df = pd.read_csv(PROCESSED_DATA_FILE)
    generate_all_plots(df)
    print("\n[SUCCESS] All visualizations generated!")

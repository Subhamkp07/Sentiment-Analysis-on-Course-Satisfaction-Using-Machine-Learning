"""
Flask Web Dashboard for Sentiment Analysis Results
===================================================
Interactive web interface to view analysis results,
predict sentiment for new text, and explore visualizations.
"""

import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, send_from_directory

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from preprocessing import TextPreprocessor
from sentiment_analysis import LexiconSentimentAnalyzer

app = Flask(__name__,
            template_folder='templates',
            static_folder='static')

# Load models and preprocessor
preprocessor = TextPreprocessor()


@app.route('/plots/<path:filename>')
def serve_plot(filename):
    """Serve plot images from the output/plots directory."""
    return send_from_directory(PLOTS_DIR, filename)


def load_best_model():
    """Load the best performing model and vectorizer."""
    # Friendly display names for models
    DISPLAY_NAMES = {
        'svm_tf-idf': 'SVM (TF-IDF)',
        'random_forest_tf-idf': 'Random Forest (TF-IDF)',
        'xgboost_tf-idf': 'XGBoost (TF-IDF)',
        'naive_bayes_tf-idf': 'Naive Bayes (TF-IDF)',
        'adaboost_tf-idf': 'AdaBoost (TF-IDF)',
    }

    try:
        # Try to load TF-IDF vectorizer and models
        tfidf_vec = joblib.load(os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl'))
        label_enc = joblib.load(os.path.join(MODELS_DIR, 'label_encoder.pkl'))

        # Try loading models in order of typical best performance
        model_names = ['svm_tf-idf', 'random_forest_tf-idf', 'xgboost_tf-idf',
                       'naive_bayes_tf-idf', 'adaboost_tf-idf']
        model = None
        loaded_name = None
        for mn in model_names:
            try:
                model = joblib.load(os.path.join(MODELS_DIR, f'{mn}.pkl'))
                loaded_name = DISPLAY_NAMES.get(mn, mn)
                break
            except:
                continue

        return tfidf_vec, label_enc, model, loaded_name
    except Exception as e:
        print(f"[WARNING] Could not load model: {e}")
        return None, None, None, None


@app.route('/')
def dashboard():
    """Main dashboard page."""
    # Load data
    try:
        df = pd.read_csv(os.path.join(OUTPUT_DIR, 'final_analysis_data.csv'))
        comparison_df = pd.read_csv(os.path.join(OUTPUT_DIR, 'model_comparison.csv'))
        course_stats = pd.read_csv(os.path.join(OUTPUT_DIR, 'course_statistics.csv'))
    except FileNotFoundError:
        return render_template('dashboard.html',
                             error="Please run main.py first to generate analysis results.")

    # Compute statistics
    total = len(df)
    positive = len(df[df['sentiment'] == 'Positive'])
    negative = len(df[df['sentiment'] == 'Negative'])
    neutral = len(df[df['sentiment'] == 'Neutral'])
    avg_rating = df['rating'].mean()

    # Model comparison data
    models_data = comparison_df.to_dict('records') if comparison_df is not None else []

    # Course data
    course_data = course_stats.to_dict('records') if course_stats is not None else []

    # Course names for dropdown
    course_names = sorted(df['course_name'].unique().tolist())

    # Recent reviews
    recent_reviews = df[['feedback', 'sentiment', 'rating', 'course_name',
                        'textblob_polarity', 'vader_compound']].head(20).to_dict('records')

    # ── Chart Data (for interactive Chart.js visualizations) ──

    # 1. Sentiment Distribution
    sentiment_counts = df['sentiment'].value_counts().to_dict()
    chart_sentiment = {
        'labels': list(sentiment_counts.keys()),
        'values': list(sentiment_counts.values())
    }

    # 2. Rating Distribution
    rating_counts = df['rating'].value_counts().sort_index()
    chart_ratings = {
        'labels': [f'★ {int(r)}' for r in rating_counts.index],
        'values': rating_counts.values.tolist()
    }

    # 3. Course Sentiment Breakdown
    course_sentiment = df.groupby(['course_name', 'sentiment']).size().unstack(fill_value=0)
    chart_course = {
        'labels': course_sentiment.index.tolist(),
        'positive': course_sentiment.get('Positive', pd.Series([0]*len(course_sentiment))).tolist(),
        'neutral': course_sentiment.get('Neutral', pd.Series([0]*len(course_sentiment))).tolist(),
        'negative': course_sentiment.get('Negative', pd.Series([0]*len(course_sentiment))).tolist()
    }

    # 4. Model Comparison Metrics
    chart_models = {
        'labels': [f"{m['Model']} ({m['Feature Type']})" for m in models_data],
        'accuracy': [round(m['Accuracy']*100, 1) for m in models_data],
        'precision': [round(m['Precision']*100, 1) for m in models_data],
        'recall': [round(m['Recall']*100, 1) for m in models_data],
        'f1': [round(m['F1-Score']*100, 1) for m in models_data],
        'cv_mean': [round(m['CV Mean']*100, 1) for m in models_data]
    }

    # 5. Lexicon Score Distribution (TextBlob vs VADER)
    sample_lexicon = df[['textblob_polarity', 'vader_compound', 'sentiment']].to_dict('records')
    chart_lexicon = {
        'textblob': [round(r['textblob_polarity'], 3) for r in sample_lexicon],
        'vader': [round(r['vader_compound'], 3) for r in sample_lexicon],
        'sentiments': [r['sentiment'] for r in sample_lexicon]
    }

    # 6. Feedback Length Distribution
    if 'feedback_length' in df.columns:
        lengths = df['feedback_length'].tolist()
        # Create histogram bins
        counts, bin_edges = np.histogram(lengths, bins=10)
        chart_lengths = {
            'labels': [f'{int(bin_edges[i])}-{int(bin_edges[i+1])}' for i in range(len(counts))],
            'values': counts.tolist()
        }
    else:
        chart_lengths = {'labels': [], 'values': []}

    # 7. Course Average Ratings
    chart_course_ratings = {
        'labels': [c['course_name'] for c in course_data],
        'values': [round(c['avg_rating'], 2) for c in course_data],
        'reviews': [c['total_reviews'] for c in course_data]
    }

    # Bundle all chart data as JSON
    chart_data = json.dumps({
        'sentiment': chart_sentiment,
        'ratings': chart_ratings,
        'course': chart_course,
        'models': chart_models,
        'lexicon': chart_lexicon,
        'lengths': chart_lengths,
        'courseRatings': chart_course_ratings
    })

    return render_template('dashboard.html',
                         total=total,
                         positive=positive,
                         negative=negative,
                         neutral=neutral,
                         avg_rating=round(avg_rating, 2),
                         positive_pct=round(positive/total*100, 1),
                         negative_pct=round(negative/total*100, 1),
                         neutral_pct=round(neutral/total*100, 1),
                         models_data=models_data,
                         course_data=course_data,
                         course_names=course_names,
                         recent_reviews=recent_reviews,
                         chart_data=chart_data)


@app.route('/predict', methods=['POST'])
def predict():
    """Predict sentiment for new text input with subject and rating context."""
    text = request.json.get('text', '')
    subject_name = request.json.get('subject_name', '')
    rating = request.json.get('rating', None)

    if not text:
        return jsonify({'error': 'No text provided'}), 400

    tfidf_vec, label_enc, model, model_name = load_best_model()
    if model is None:
        return jsonify({'error': 'No trained model available. Run main.py first.'}), 500

    # Preprocess
    processed = preprocessor.preprocess(text)

    # Vectorize
    features = tfidf_vec.transform([processed])

    # Predict from ML model
    prediction = model.predict(features)[0]
    ml_label = label_enc.inverse_transform([prediction])[0]

    # Get probabilities if available
    probs = {}
    try:
        prob_values = model.predict_proba(features)[0]
        for cls, prob in zip(label_enc.classes_, prob_values):
            probs[cls] = round(float(prob) * 100, 1)
    except:
        pass

    # ── Lexicon-based analysis ──
    lexicon_analyzer = LexiconSentimentAnalyzer()
    textblob_pol = lexicon_analyzer.textblob_polarity(text)
    vader_comp = lexicon_analyzer.vader_compound(text)
    textblob_label = lexicon_analyzer.textblob_label(textblob_pol)
    vader_label = lexicon_analyzer.vader_label(vader_comp)

    # ── Rating-based sentiment ──
    rating_sentiment = None
    rating_val = None
    if rating is not None:
        try:
            rating_val = int(rating)
            if rating_val <= NEGATIVE_THRESHOLD:
                rating_sentiment = 'Negative'
            elif rating_val >= POSITIVE_THRESHOLD:
                rating_sentiment = 'Positive'
            else:
                rating_sentiment = 'Neutral'
        except (ValueError, TypeError):
            rating_val = None

    # ── Combined / final prediction ──
    # Uses a voting mechanism: ML model + TextBlob + VADER + Rating
    votes = [ml_label, textblob_label, vader_label]
    if rating_sentiment:
        votes.append(rating_sentiment)

    from collections import Counter
    vote_counts = Counter(votes)
    combined_sentiment = vote_counts.most_common(1)[0][0]

    # ── Subject-specific insights ──
    subject_insights = {}
    if subject_name:
        try:
            df = pd.read_csv(os.path.join(OUTPUT_DIR, 'final_analysis_data.csv'))
            course_df = df[df['course_name'] == subject_name]
            if not course_df.empty:
                total_reviews = len(course_df)
                sent_dist = course_df['sentiment'].value_counts().to_dict()
                avg_course_rating = round(course_df['rating'].mean(), 2)
                positive_pct = round(sent_dist.get('Positive', 0) / total_reviews * 100, 1)
                negative_pct = round(sent_dist.get('Negative', 0) / total_reviews * 100, 1)
                neutral_pct = round(sent_dist.get('Neutral', 0) / total_reviews * 100, 1)

                # Determine overall course health
                if positive_pct >= 60:
                    course_health = 'Excellent'
                    health_icon = '🟢'
                elif positive_pct >= 40:
                    course_health = 'Good'
                    health_icon = '🟡'
                else:
                    course_health = 'Needs Improvement'
                    health_icon = '🔴'

                subject_insights = {
                    'course_name': subject_name,
                    'total_reviews': total_reviews,
                    'avg_rating': avg_course_rating,
                    'positive_pct': positive_pct,
                    'negative_pct': negative_pct,
                    'neutral_pct': neutral_pct,
                    'course_health': course_health,
                    'health_icon': health_icon
                }
        except Exception:
            pass

    # ── Generate recommendation ──
    recommendation = ''
    if rating_val and subject_name:
        if combined_sentiment == 'Positive' and rating_val >= 4:
            recommendation = f'The student is highly satisfied with {subject_name}. Continue the excellent work!'
        elif combined_sentiment == 'Positive' and rating_val <= 3:
            recommendation = f'The feedback text is positive, but the rating for {subject_name} is moderate. There may be specific areas that need improvement despite overall satisfaction.'
        elif combined_sentiment == 'Negative' and rating_val >= 4:
            recommendation = f'Despite a good rating, the feedback text reveals concerns about {subject_name}. Explore qualitative issues like teaching style or content relevance.'
        elif combined_sentiment == 'Negative' and rating_val <= 2:
            recommendation = f'Both feedback and rating indicate dissatisfaction with {subject_name}. Immediate action is recommended — review curriculum, teaching methods, and student support.'
        elif combined_sentiment == 'Neutral':
            recommendation = f'The student has a mixed or indifferent opinion about {subject_name}. Consider collecting more detailed feedback to identify specific improvements.'
        else:
            recommendation = f'The feedback for {subject_name} is moderate. Monitor ongoing trends and consider targeted improvements.'
    elif combined_sentiment == 'Positive':
        recommendation = 'The feedback indicates satisfaction. Keep up the good work!'
    elif combined_sentiment == 'Negative':
        recommendation = 'The feedback shows dissatisfaction. Consider investigating the root causes.'
    else:
        recommendation = 'The feedback is neutral. Gather more input to understand areas for improvement.'

    return jsonify({
        'sentiment': combined_sentiment,
        'ml_sentiment': ml_label,
        'textblob_sentiment': textblob_label,
        'vader_sentiment': vader_label,
        'rating_sentiment': rating_sentiment,
        'textblob_polarity': round(textblob_pol, 4),
        'vader_compound': round(vader_comp, 4),
        'processed_text': processed,
        'probabilities': probs,
        'model_used': model_name,
        'subject_name': subject_name,
        'rating': rating_val,
        'recommendation': recommendation,
        'subject_insights': subject_insights
    })


if __name__ == '__main__':
    print("\n🌐 Starting Sentiment Analysis Dashboard...")
    print("   Open http://localhost:5000 in your browser")
    app.run(debug=True, port=5000)

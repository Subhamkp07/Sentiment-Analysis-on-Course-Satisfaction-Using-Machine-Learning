# Sentiment Analysis on Course Satisfaction Using Machine Learning

## Project Overview

This project analyzes student feedback to evaluate course satisfaction using **Natural Language Processing (NLP)** and **Machine Learning** techniques. It automates the process of extracting sentiments from student reviews and classifying them as **Positive**, **Negative**, or **Neutral**.

## Features

- **Text Preprocessing Pipeline**: Contraction expansion, lowercasing, stop-word removal, punctuation/digit removal, tokenization, and lemmatization
- **Lexicon-Based Analysis**: TextBlob and VADER sentiment scoring
- **Feature Extraction**: Bag of Words (BoW) and TF-IDF vectorization
- **ML Classifiers**: Naïve Bayes, SVM, Random Forest, AdaBoost, and XGBoost
- **Comprehensive Visualizations**: Sentiment distributions, word clouds, model comparisons, confusion matrices
- **Interactive Web Dashboard**: Flask-based UI with live sentiment prediction

## Project Structure

```
Tutor/
├── data/
│   └── student_feedback.csv          # Raw student feedback dataset
├── models/                           # Saved ML models & vectorizers
├── output/
│   ├── plots/                        # Generated visualization plots
│   ├── model_comparison.csv          # Model performance comparison
│   ├── course_statistics.csv         # Course-level analysis
│   └── final_analysis_data.csv       # Complete analyzed dataset
├── templates/
│   └── dashboard.html                # Web dashboard template
├── config.py                         # Project configuration
├── preprocessing.py                  # Text preprocessing module
├── sentiment_analysis.py             # Lexicon-based analysis (TextBlob + VADER)
├── feature_extraction.py             # BoW & TF-IDF feature extraction
├── model_training.py                 # ML model training & evaluation
├── visualizations.py                 # Chart & plot generation
├── main.py                           # Main pipeline script
├── app.py                            # Flask web dashboard
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

## Installation

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Analysis Pipeline

```bash
python main.py
```

This executes the complete workflow:
1. Data loading & text preprocessing
2. Lexicon-based sentiment analysis (TextBlob + VADER)
3. Feature extraction (BoW + TF-IDF)
4. ML model training & evaluation (5 classifiers × 2 feature types)
5. Visualization generation
6. Insights & recommendations

### 3. Launch the Web Dashboard

```bash
python app.py
```

Open `http://localhost:5000` in your browser.

## ML Models Used

| Model | Description |
|-------|-------------|
| **Naïve Bayes** | Probabilistic classifier based on Bayes' theorem |
| **SVM** | Finds optimal hyperplane for classification |
| **Random Forest** | Ensemble of decision trees |
| **AdaBoost** | Adaptive boosting with weak learners |
| **XGBoost** | Gradient boosting with regularization |

## Technologies

- **Python 3.8+**
- **NLTK** – Natural Language Toolkit for text processing
- **TextBlob** – Simplified text processing & sentiment analysis
- **VADER** – Valence Aware Dictionary for Sentiment Reasoning
- **scikit-learn** – ML model training & evaluation
- **XGBoost** – Gradient boosting framework
- **matplotlib / seaborn** – Data visualization
- **WordCloud** – Word cloud generation
- **Flask** – Web framework for dashboard

## Output

After running `main.py`, you will find:

- **Trained models** saved in `models/` directory
- **Visualization plots** in `output/plots/`
- **Performance comparison** in `output/model_comparison.csv`
- **Course statistics** in `output/course_statistics.csv`
- **Complete analyzed data** in `output/final_analysis_data.csv`

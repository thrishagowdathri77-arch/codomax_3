# Amazon Product Review Sentiment Analysis

ML model that classifies Amazon product reviews as positive or negative.

## Dataset
Amazon Polarity (Hugging Face), 30,000 reviews used. 80/20 train-test split.

## Approach
- Text cleaning (lowercase, removed HTML and special characters)
- TF-IDF features (5000 features, unigrams and bigrams)
- Logistic Regression (Scikit-learn)

## Results
- Accuracy: 86.83%
- F1-score: 0.874

## Tech Stack
Python, Google Colab, Pandas, NumPy, Scikit-learn

## How to Run
1. Open the notebook in Google Colab
2. Run all cells
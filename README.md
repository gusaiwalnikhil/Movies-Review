# 🎬 Movie Review Sentiment Analysis

This project applies **Natural Language Processing (NLP)** and **Machine
Learning** to classify movie reviews as **positive** or **negative**. It
leverages text preprocessing, TF-IDF feature extraction, and a **Naive
Bayes classifier** to build a sentiment analysis model.

------------------------------------------------------------------------

##  Project Overview

The goal of this project is to automatically determine whether a movie
review expresses a positive or negative sentiment. The workflow
includes: - Reading and labeling raw IMDB review data. - Cleaning and
preprocessing text (removing tags, special characters, and stopwords). -
Converting reviews into numerical vectors using **TF-IDF**. - Training a
**Multinomial Naive Bayes** classifier. - Predicting the sentiment of
unseen reviews.

------------------------------------------------------------------------

##  Dataset

-   **Source**: IMDB Movie Review dataset (`aclImdb`).
-   **Structure**:
    -   `train/pos`: Positive reviews.
    -   `train/neg`: Negative reviews.
-   **Data Preparation**:
    -   Each review is labeled as `1` (positive) or `0` (negative).
    -   Reviews are combined into a DataFrame with columns:
        -   `review`: The text content.
        -   `sentiment`: Sentiment label.

------------------------------------------------------------------------

## Tech Stack

-   **Python** (Pandas, NumPy, Matplotlib, TQDM)
-   **NLTK**: Stopword removal
-   **Scikit-learn**: TF-IDF Vectorizer, MultinomialNB classifier
-   **Regular Expressions (Regex)**: Text cleaning

------------------------------------------------------------------------

##  Implementation Steps

1.  **Import dependencies**

    ``` python
    import pandas as pd
    import os
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    ```

2.  **Load dataset**

    -   Read positive and negative reviews from directories.
    -   Assign labels (1 = pos, 0 = neg).

3.  **Preprocess data**

    -   Remove HTML tags and special characters.
    -   Convert to lowercase.
    -   Remove stopwords (including "movie").
    -   Tokenize cleaned text.

4.  **Feature extraction**

    -   Use **TF-IDF Vectorizer** to convert text into numerical
        vectors.

5.  **Model training**

    -   Apply **Multinomial Naive Bayes** classifier.
    -   Train using TF-IDF features.

6.  **Prediction function**

    ``` python
    def ham_spam(text):
        test = bag_of_words.transform([text])
        return mn.predict(test)[0]
    ```

7.  **Sample evaluation**

    -   Randomly select reviews and test predictions.
    -   Output sentiment as:
        -   `"You gave positive Review"`
        -   `"You gave negative Review"`

------------------------------------------------------------------------

##  Evaluation

-   Model performance can be measured with **accuracy, precision,
    recall, and F1-score** (not explicitly shown in the notebook, but
    can be added).
-   Demonstrates predictions on random reviews.

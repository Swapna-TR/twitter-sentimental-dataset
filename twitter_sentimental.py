# 1. IMPORT LIBRARIES
import pandas as pd
import numpy as np
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# Download NLTK data
nltk.download('stopwords')
nltk.download('wordnet')


# 2. LOAD DATASET
df = pd.read_csv("twitter_training.csv", header=None)
df.columns = ["id", "entity", "sentiment", "text"]

print("Dataset Shape:", df.shape)
print("\nSample Data:")
print(df.head())

print("\nSentiment Distribution:")
print(df['sentiment'].value_counts())

# 3. DATA CLEANING
# Remove null values
df = df.dropna()

# Convert text to string (safety)
df['text'] = df['text'].astype(str)

# 4. TEXT PREPROCESSING FUNCTION
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def preprocess_text(text):
    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove special characters & numbers
    text = re.sub(r'[^a-zA-Z]', ' ', text)

    # Tokenization
    words = text.split()

    # Remove stopwords + Lemmatization
    words = [lemmatizer.lemmatize(word)
             for word in words if word not in stop_words]

    return " ".join(words)


# Apply preprocessing
df['clean_text'] = df['text'].apply(preprocess_text)

print("\nCleaned Text Sample:")
print(df[['text', 'clean_text']].head())


# 5. FEATURE ENGINEERING
# Bag of Words
bow_vectorizer = CountVectorizer(max_features=5000)
X_bow = bow_vectorizer.fit_transform(df['clean_text']).toarray()
# TF-IDF
tfidf_vectorizer = TfidfVectorizer(max_features=5000)
X_tfidf = tfidf_vectorizer.fit_transform(df['clean_text']).toarray()

y = df['sentiment']


# 6. TRAIN-TEST SPLI
X_train_bow, X_test_bow, y_train, y_test = train_test_split(
    X_bow, y, test_size=0.2, random_state=42
)

X_train_tfidf, X_test_tfidf, _, _ = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42
)

# 7. MODEL TRAINING FUNCTION


def train_and_evaluate(model, X_train, X_test, y_train, y_test, model_name):

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("\n" + "="*50)
    print(f"{model_name} Results")
    print("="*50)

    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred, average='weighted'))
    print("Recall   :", recall_score(y_test, y_pred, average='weighted'))
    print("F1 Score :", f1_score(y_test, y_pred, average='weighted'))

    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))


# 8. MODEL BUILDING & EVALUATION
# Using TF-IDF
# Logistic Regression
lr = LogisticRegression(max_iter=200)
train_and_evaluate(lr, X_train_tfidf, X_test_tfidf, y_train,
                   y_test, "Logistic Regression (TF-IDF)")

# Naive Bayes
nb = MultinomialNB()
train_and_evaluate(nb, X_train_tfidf, X_test_tfidf,
                   y_train, y_test, "Naive Bayes (TF-IDF)")

# Decision Tree
dt = DecisionTreeClassifier()
train_and_evaluate(dt, X_train_tfidf, X_test_tfidf, y_train,
                   y_test, "Decision Tree (TF-IDF)")


# Using Bag of Words
# Logistic Regression
train_and_evaluate(LogisticRegression(max_iter=200),
                   X_train_bow, X_test_bow, y_train, y_test,
                   "Logistic Regression (BoW)")

# Naive Bayes
train_and_evaluate(MultinomialNB(),
                   X_train_bow, X_test_bow, y_train, y_test,
                   "Naive Bayes (BoW)")

# Decision Tree
train_and_evaluate(DecisionTreeClassifier(),
                   X_train_bow, X_test_bow, y_train, y_test,
                   "Decision Tree (BoW)")

# 9. FINAL INSIGHTS (PRINT)
print("\n" + "="*60)
print("FINAL INSIGHTS")
print("="*60)
print("""
1. TF-IDF generally performs better than Bag of Words because it gives importance to meaningful words.
2. Naive Bayes works very well with text data due to probability-based learning.
3. Logistic Regression gives stable and balanced results.
4. Decision Tree may overfit in some cases.

Best combination:
Preprocessing + TF-IDF + Logistic Regression / Naive Bayes
""")

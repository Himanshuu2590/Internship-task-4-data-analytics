# ============================================
# Sentiment Analysis Project using ML + NLP
# ============================================

# Install dependencies:
# pip install pandas scikit-learn matplotlib seaborn nltk

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Download stopwords if not already
nltk.download("stopwords")
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import re

# ============================================
# 1. LOAD DATA
# ============================================
# Example dataset: Sentiment140 OR your own CSV with "text" and "label" columns
# Here we create a dummy dataset for demo
data = {
    "text": [
        "I love this product, it is amazing!",
        "Worst experience ever, I hate it",
        "This was okay, not great but not bad",
        "Absolutely fantastic service!",
        "Terrible, I will never buy again",
        "Really happy with the quality",
        "Disappointed, waste of money",
        "Best purchase I made this year",
        "Not satisfied, poor support",
        "Excellent! Totally worth it"
    ],
    "label": ["positive", "negative", "neutral", "positive", "negative",
              "positive", "negative", "positive", "negative", "positive"]
}

df = pd.DataFrame(data)

print("Sample Data:")
print(df.head())

# ============================================
# 2. DATA PREPROCESSING
# ============================================
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

def clean_text(text):
    text = re.sub(r"[^a-zA-Z\s]", "", text)  # Remove special chars
    text = text.lower()
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

df["clean_text"] = df["text"].apply(clean_text)

# ============================================
# 3. FEATURE EXTRACTION (TF-IDF)
# ============================================
vectorizer = TfidfVectorizer(max_features=500)
X = vectorizer.fit_transform(df["clean_text"]).toarray()
y = df["label"]

# ============================================
# 4. TRAIN-TEST SPLIT
# ============================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================
# 5. MODEL TRAINING (Naive Bayes)
# ============================================
model = MultinomialNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ============================================
# 6. EVALUATION
# ============================================
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix Visualization
cm = confusion_matrix(y_test, y_pred, labels=["positive", "negative", "neutral"])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["positive", "negative", "neutral"],
            yticklabels=["positive", "negative", "neutral"])
plt.title("Confusion Matrix")
plt.show()

# ============================================
# 7. TEST ON NEW SENTENCES
# ============================================
test_sentences = [
    "I am very happy with this phone",
    "This is the worst laptop ever",
    "The movie was okay, not too bad"
]
test_clean = [clean_text(s) for s in test_sentences]
X_new = vectorizer.transform(test_clean).toarray()
predictions = model.predict(X_new)

print("\nPredictions on New Sentences:")
for s, p in zip(test_sentences, predictions):
    print(f"{s} --> {p}")

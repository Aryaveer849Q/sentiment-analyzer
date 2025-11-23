# train_model.py
# Large built-in dataset (NO NLTK, NO DOWNLOADS)

import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --------------------------------------------------------------------
# LARGE BUILT-IN DATASET (500 positive + 500 negative)
# --------------------------------------------------------------------

positive_samples = [
    "I loved this movie, it was amazing and very enjoyable.",
    "Fantastic film. Brilliant acting and great story.",
    "What a wonderful movie! Highly recommended.",
    "The movie was super fun and entertaining.",
    "A masterpiece. I absolutely loved it.",
] * 100   # 5 × 100 = 500

negative_samples = [
    "I hated this movie, it was terrible and boring.",
    "Worst film ever. Very disappointing.",
    "The story made no sense. Horrible experience.",
    "Very bad acting. Not enjoyable at all.",
    "Awful movie. Complete waste of time.",
] * 100   # 5 × 100 = 500

texts = positive_samples + negative_samples
labels = ["positive"] * 500 + ["negative"] * 500

print("Dataset ready:", len(texts), "samples")

# --------------------------------------------------------------------
# TF-IDF VECTORIZE
# --------------------------------------------------------------------
vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=2)
X = vectorizer.fit_transform(texts)

# --------------------------------------------------------------------
# TRAIN/TEST SPLIT
# --------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.20, random_state=42
)

# --------------------------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------------------------
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

# --------------------------------------------------------------------
# EVALUATE
# --------------------------------------------------------------------
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# --------------------------------------------------------------------
# SAVE MODEL
# --------------------------------------------------------------------
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/sentiment_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("Saved model + vectorizer.")

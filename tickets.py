
import pandas as pd
import re
import sys

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]


# 1. Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# 2. Build NLP model
def build_text_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2)
        )),
        ("nb", MultinomialNB(alpha=0.1))
    ])


# 3. Train and evaluate
def train_and_evaluate(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=0.25,
        stratify=df["category"],
        random_state=42
    )

    model = build_text_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(accuracy_score(y_test, predictions), 3),
        "macro_f1": round(
            f1_score(y_test, predictions, average="macro"), 3
        )
    }

    return model, metrics, X_test, y_test


# 4. Find top words
def top_words(model, category, n=5):
    tfidf = model.named_steps["tfidf"]
    nb = model.named_steps["nb"]

    words = tfidf.get_feature_names_out()
    class_index = list(nb.classes_).index(category)
    scores = nb.feature_log_prob_[class_index]

    order = sorted(
        range(len(words)),
        key=lambda i: (-scores[i], words[i])
    )

    return [words[i] for i in order[:n]]


# 5. Predict ticket
def predict_ticket(model, text, min_confidence=0.5):
    probabilities = model.predict_proba([text])[0]

    best_index = probabilities.argmax()
    probability = probabilities[best_index]
    category = model.classes_[best_index]

    if probability < min_confidence:
        category = "needs_human"

    return str(category), round(float(probability), 2)


# 6. Main program
def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    if not argv:
        print(
            'Usage: python tickets.py "<ticket text>"',
            file=sys.stderr
        )
        return 1

    df = pd.read_csv("data/tickets.csv")

    model = build_text_model()
    model.fit(df["text"], df["category"])

    text = " ".join(argv)

    category, probability = predict_ticket(model, text)

    if category == "needs_human":
        print(
            f"needs_human ({probability:.2f}) - send to a support agent"
        )
    else:
        print(f"{category} ({probability:.2f})")

    return 0


if __name__ == "__main__":
    sys.exit(main())

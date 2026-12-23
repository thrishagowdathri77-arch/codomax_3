import pandas as pd, numpy as np, re
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# Real Amazon product reviews (label 0 = negative, 1 = positive)
data = load_dataset("fancyzhx/amazon_polarity", split="train[:30000]")
df = pd.DataFrame(data)
df["review"] = df["title"] + " " + df["content"]
df = df[["review", "label"]]
print(df.shape)
print(df["label"].value_counts())

def clean(t):
    t = str(t).lower()
    t = re.sub(r"<.*?>", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

df["clean"] = df["review"].apply(clean)

X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])

tfidf = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2))
Xtr = tfidf.fit_transform(X_train)
Xte = tfidf.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(Xtr, y_train)

pred = model.predict(Xte)
print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("F1-score:", round(f1_score(y_test, pred), 4))
print(classification_report(y_test, pred, target_names=["Negative", "Positive"]))
print(confusion_matrix(y_test, pred))

def predict_sentiment(text):
    return "Positive" if model.predict(tfidf.transform([clean(text)]))[0] == 1 else "Negative"

for r in ["Amazing product, totally worth it!",
          "Stopped working after two days. Awful.",
          "Good quality and fast delivery",
          "Waste of money, very disappointed"]:
    print(r, "->", predict_sentiment(r))
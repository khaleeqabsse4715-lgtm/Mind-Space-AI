"""Train and evaluate Mind Space mood models. Run from repo root: python src/train.py"""
import json, time, os, joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score, accuracy_score, classification_report, ConfusionMatrixDisplay

SEED = 42
os.makedirs("models", exist_ok=True); os.makedirs("reports", exist_ok=True)

# ---- data: single-label GoEmotions -> 5 moods
ds = load_dataset("google-research-datasets/go_emotions", "simplified")
names = ds["train"].features["labels"].feature.names
df = pd.concat([pd.DataFrame(ds[s]) for s in ds])
df = df[df["labels"].apply(len) == 1].copy()
df["label"] = df["labels"].apply(lambda x: names[x[0]])
MAP = {
    **{k: "Joy" for k in ["admiration", "amusement", "excitement", "gratitude", "joy", "love", "optimism", "pride", "relief"]},
    **{k: "Sadness" for k in ["sadness", "grief", "disappointment", "remorse", "embarrassment"]},
    **{k: "Anger" for k in ["anger", "annoyance", "disgust", "disapproval"]},
    **{k: "Anxiety" for k in ["fear", "nervousness"]},
    "neutral": "Neutral",
}
df["mood"] = df["label"].map(MAP)
df = df.dropna(subset=["mood"])
print(df["mood"].value_counts())

# ---- split 70/15/15 stratified, before any fitting
X_tr, X_tmp, y_tr, y_tmp = train_test_split(df["text"], df["mood"], test_size=0.30, stratify=df["mood"], random_state=SEED)
X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
print("sizes train/val/test:", len(X_tr), len(X_val), len(X_te))


def make(clf):
    return Pipeline([("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2)), ("clf", clf)])


models = {
    "Majority": make(DummyClassifier(strategy="most_frequent")),
    "LogReg": make(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
    "DecisionTree": make(DecisionTreeClassifier(max_depth=30, class_weight="balanced", random_state=SEED)),
}

# ---- train + validation (tuning only here)
val_scores, train_scores = {}, {}
for n, m in models.items():
    m.fit(X_tr, y_tr)
    train_scores[n] = f1_score(y_tr, m.predict(X_tr), average="macro")
    val_scores[n] = f1_score(y_val, m.predict(X_val), average="macro")
    print(f"{n}: train macro-F1={train_scores[n]:.3f}  val macro-F1={val_scores[n]:.3f}")

# ---- overfitting curve for Decision Tree
depths = [3, 5, 10, 20, 30, 50]; trs, vas = [], []
for d in depths:
    p = make(DecisionTreeClassifier(max_depth=d, class_weight="balanced", random_state=SEED)).fit(X_tr, y_tr)
    trs.append(f1_score(y_tr, p.predict(X_tr), average="macro"))
    vas.append(f1_score(y_val, p.predict(X_val), average="macro"))
plt.plot(depths, trs, label="train"); plt.plot(depths, vas, label="validation")
plt.xlabel("Decision Tree max depth"); plt.ylabel("Macro-F1"); plt.legend()
plt.title("Train vs validation macro-F1"); plt.savefig("reports/overfit_curve.png", dpi=150); plt.close()
print("depth curve (depth, train, val):", list(zip(depths, np.round(trs, 3), np.round(vas, 3))))

# ---- select by VALIDATION only
best_name = max(["LogReg", "DecisionTree"], key=lambda k: val_scores[k])
best = models[best_name]
print("Selected model:", best_name)

# ---- TEST set: used once
results = {}
for n, m in models.items():
    pr = m.predict(X_te)
    results[n] = {"accuracy": accuracy_score(y_te, pr), "macro_f1": f1_score(y_te, pr, average="macro")}
    print(n, "TEST:", results[n])
pred = best.predict(X_te)
print(classification_report(y_te, pred))
ConfusionMatrixDisplay.from_predictions(y_te, pred, xticks_rotation=45)
plt.title(f"Confusion matrix: {best_name} (test)"); plt.tight_layout()
plt.savefig("reports/confusion_matrix.png", dpi=150); plt.close()

# ---- error analysis: 10 random wrong test examples
proba = best.predict_proba(X_te)
err = pd.DataFrame({"text": X_te.values, "true": y_te.values, "pred": pred, "confidence": proba.max(axis=1)})
err = err[err["true"] != err["pred"]].sample(10, random_state=SEED)
err["cause (fill in yourself)"] = ""
err.to_csv("reports/error_analysis.csv", index=False)
print(err.to_string())

# ---- latency
t = time.time()
for _ in range(100):
    best.predict_proba(["I am so stressed about my exam tomorrow"])
latency_ms = (time.time() - t) / 100 * 1000
print(f"avg prediction latency: {latency_ms:.1f} ms")

# ---- clustering themes (technique 2)
tv = TfidfVectorizer(max_features=5000, stop_words="english", min_df=3)
Xc = tv.fit_transform(X_tr)
km = KMeans(n_clusters=6, n_init=10, random_state=SEED).fit(Xc)
terms = np.array(tv.get_feature_names_out())
themes = {}
for c in range(6):
    top = terms[np.argsort(km.cluster_centers_[c])[::-1][:5]]
    themes[c] = ", ".join(top)
    print("theme", c, "->", themes[c])

# ---- save for the app
joblib.dump(best, "models/mood_model.joblib")
joblib.dump({"vec": tv, "km": km, "themes": themes}, "models/themes.joblib")
json.dump({"selected": best_name, "train_f1": train_scores, "val_f1": val_scores,
           "test": results, "latency_ms": latency_ms}, open("reports/metrics.json", "w"), indent=2)
print("saved.")

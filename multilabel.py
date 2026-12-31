"""Multi-label emotion classification on GoEmotions (28 labels).

The regularisation strength and the per-label decision thresholds are chosen on the dev split;
the test split is scored once with those choices locked.
"""
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, hamming_loss, accuracy_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

LABELS = [l.strip() for l in open("emotions.txt") if l.strip()]


def load(name):
    df = pd.read_csv(f"{name}.tsv", sep="\t", header=None, names=["text", "labels", "id"], quoting=3)
    y = [[int(i) for i in str(s).split(",") if str(s).strip() != ""] for s in df["labels"]]
    return df["text"].astype(str).tolist(), y


tr_x, tr_y = load("train")
va_x, va_y = load("dev")
te_x, te_y = load("test")

mlb = MultiLabelBinarizer(classes=list(range(len(LABELS))))
Ytr = mlb.fit_transform(tr_y)
Yva = mlb.transform(va_y)
Yte = mlb.transform(te_y)

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, strip_accents="unicode")
Xtr = vec.fit_transform(tr_x)
Xva = vec.transform(va_x)
Xte = vec.transform(te_x)


def scores(Y, P, thr):
    pred = (P >= thr).astype(int) if np.isscalar(thr) else (P >= np.array(thr)[None, :]).astype(int)
    top1 = P.argmax(1)
    true_top1 = Y[np.arange(len(Y)), top1]
    return {
        "micro_f1": float(f1_score(Y, pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(Y, pred, average="macro", zero_division=0)),
        "precision_at_1": float(true_top1.mean()),
        "hamming": float(hamming_loss(Y, pred)),
        "subset_acc": float(accuracy_score(Y, pred)),
        "mean_labels_pred": float(pred.sum(1).mean()),
    }


best = None
for C in (0.5, 2.0):
    clf = OneVsRestClassifier(LogisticRegression(C=C, max_iter=1000, n_jobs=1))
    clf.fit(Xtr, Ytr)
    P = clf.predict_proba(Xva)
    s = scores(Yva, P, 0.5)
    if best is None or s["micro_f1"] > best[1]["micro_f1"]:
        best = (C, s, clf, P)
C, va_scores, clf, Pva = best

# per-label thresholds chosen on dev to maximise that label's F1
thr = []
for j in range(Yva.shape[1]):
    best_t, best_f = 0.5, -1
    for t in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6):
        f = f1_score(Yva[:, j], (Pva[:, j] >= t).astype(int), zero_division=0)
        if f > best_f:
            best_f, best_t = f, t
    thr.append(best_t)

res = {"labels": LABELS, "C": C, "thresholds": thr, "n_train": len(tr_x), "n_dev": len(va_x), "n_test": len(te_x)}
res["dev_at_0.5"] = va_scores
res["dev_at_tuned"] = scores(Yva, Pva, thr)

# frequency baseline: always predict the k most frequent labels
freq = Ytr.mean(0)
top3 = np.argsort(-freq)[:3]
base_pred = np.zeros_like(Yte)
base_pred[:, top3] = 1
res["baseline_top3_freq"] = {
    "labels": [LABELS[i] for i in top3],
    "micro_f1": float(f1_score(Yte, base_pred, average="micro", zero_division=0)),
    "macro_f1": float(f1_score(Yte, base_pred, average="macro", zero_division=0)),
    "hamming": float(hamming_loss(Yte, base_pred)),
}

Pte = clf.predict_proba(Xte)
res["test_at_0.5"] = scores(Yte, Pte, 0.5)
res["test_at_tuned"] = scores(Yte, Pte, thr)
res["label_support_test"] = {LABELS[j]: int(Yte[:, j].sum()) for j in range(len(LABELS))}
json.dump(res, open("results.json", "w"), indent=1)
print(json.dumps({k: res[k] for k in ("C", "dev_at_0.5", "dev_at_tuned", "test_at_0.5", "test_at_tuned", "baseline_top3_freq")}, indent=1))

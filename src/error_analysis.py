"""Step 6: error analysis on the TEST split.

* lists of false positives / false negatives for every selected model
* overlap of errors between models
* length of misclassified emails
* most influential TF-IDF terms (Logistic Regression coefficients)
* "novelty" analysis: performance on test emails that are lexically far from every
  training email (a proxy for previously unseen phishing content)
* leakage check: highest train/test cosine similarity after de-duplication
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .evaluate import DEEP, LR, SHALLOW, metrics
from .features import load_splits


def max_train_similarity(X_test, X_train, chunk=500):
    out = np.empty(X_test.shape[0], dtype=np.float32)
    for s in range(0, X_test.shape[0], chunk):
        out[s:s + chunk] = (X_test[s:s + chunk] @ X_train.T).max(axis=1).toarray().ravel()
    return out


def main():
    splits = load_splits()
    test = splits["test"].copy()
    pt = pd.read_csv(C.RESULTS / "probabilities_test.csv")
    selected = json.load(open(C.MODELS_DIR / "selected_mlp_seeds.json"))
    col_of = {LR: LR, SHALLOW: f"{SHALLOW} | seed {selected[SHALLOW]['seed']}",
              DEEP: f"{DEEP} | seed {selected[DEEP]['seed']}"}
    y = test["label"].to_numpy()
    test["n_chars"] = test["text"].str.len()
    test["n_words"] = test["text"].str.split().str.len()

    pred = {m: (pt[col_of[m]].to_numpy() >= C.THRESHOLD).astype(int) for m in col_of}

    # ---------- FP / FN example files ----------
    rows = []
    for m in col_of:
        p = pt[col_of[m]].to_numpy()
        for kind, mask in (("false_positive", (pred[m] == 1) & (y == 0)),
                           ("false_negative", (pred[m] == 0) & (y == 1))):
            for i in np.where(mask)[0]:
                rows.append({"model": m, "error_type": kind, "test_index": i,
                             "p_phishing": round(float(p[i]), 4), "n_words": int(test.n_words[i]),
                             "text_excerpt": test.text[i][:400]})
    err = pd.DataFrame(rows)
    err.to_csv(C.TABLES / "misclassified_test_emails.csv", index=False)

    # ---------- overlap of errors ----------
    wrong = {m: pred[m] != y for m in col_of}
    overlap = pd.DataFrame([
        {"set": "misclassified by all three models", "count": int((wrong[LR] & wrong[SHALLOW] & wrong[DEEP]).sum())},
        {"set": "only Logistic Regression wrong", "count": int((wrong[LR] & ~wrong[SHALLOW] & ~wrong[DEEP]).sum())},
        {"set": "only Shallow MLP wrong", "count": int((~wrong[LR] & wrong[SHALLOW] & ~wrong[DEEP]).sum())},
        {"set": "only Deep MLP wrong", "count": int((~wrong[LR] & ~wrong[SHALLOW] & wrong[DEEP]).sum())},
        {"set": "both MLPs wrong, LR right", "count": int((~wrong[LR] & wrong[SHALLOW] & wrong[DEEP]).sum())},
        {"set": "LR wrong + exactly one MLP wrong",
         "count": int((wrong[LR] & (wrong[SHALLOW] ^ wrong[DEEP])).sum())},
        {"set": "misclassified by at least one model", "count": int((wrong[LR] | wrong[SHALLOW] | wrong[DEEP]).sum())},
    ])
    overlap.to_csv(C.TABLES / "error_overlap.csv", index=False)

    # ---------- length of errors ----------
    length_rows = []
    for m in col_of:
        for name, mask in (("correct", ~wrong[m]),
                           ("false positive", (pred[m] == 1) & (y == 0)),
                           ("false negative", (pred[m] == 0) & (y == 1))):
            length_rows.append({"model": m, "group": name, "n": int(mask.sum()),
                                "median_words": float(np.median(test.n_words[mask])) if mask.any() else np.nan})
    pd.DataFrame(length_rows).to_csv(C.TABLES / "error_length.csv", index=False)

    # ---------- LR coefficients ----------
    vec = joblib.load(C.MODELS_DIR / "tfidf_vectorizer.joblib")
    lr = joblib.load(C.MODELS_DIR / "logreg.joblib")
    terms = np.array(vec.get_feature_names_out())
    coef = lr.coef_.ravel()
    k = 20
    top_p, top_s = np.argsort(coef)[-k:][::-1], np.argsort(coef)[:k]
    pd.DataFrame({"phishing_term": terms[top_p], "phishing_coef": coef[top_p].round(3),
                  "safe_term": terms[top_s], "safe_coef": coef[top_s].round(3)}) \
        .to_csv(C.TABLES / "top_logreg_terms.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    ax[0].barh(terms[top_p][::-1], coef[top_p][::-1], color="#E45756")
    ax[0].set_title("Strongest phishing indicators")
    ax[1].barh(terms[top_s][::-1], -coef[top_s][::-1], color="#4C78A8")
    ax[1].set_title("Strongest safe-email indicators")
    for a in ax:
        a.set_xlabel("|LR coefficient|")
        a.tick_params(axis="y", labelsize=9)
    fig.suptitle("Logistic Regression: most influential TF-IDF terms")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "top_logreg_terms.png", dpi=150)
    plt.close(fig)

    # ---------- novelty / leakage analysis ----------
    X_tr = vec.transform(splits["train"]["text"])
    X_te = vec.transform(test["text"])
    sim = max_train_similarity(X_te, X_tr)
    test["max_train_cosine"] = sim
    leak = pd.DataFrame({
        "statistic": ["max cosine(test, train)", "median of per-email max cosine",
                      "test emails with max cosine >= 0.90", "test emails with max cosine >= 0.80"],
        "value": [float(sim.max()), float(np.median(sim)), int((sim >= 0.90).sum()), int((sim >= 0.80).sum())],
    })
    leak.to_csv(C.TABLES / "train_test_similarity.csv", index=False)

    q = np.quantile(sim, [1 / 3, 2 / 3])
    bins = [("low similarity (most novel third)", sim < q[0]),
            ("medium similarity", (sim >= q[0]) & (sim < q[1])),
            ("high similarity (most familiar third)", sim >= q[1])]
    nov = []
    for name, mask in bins:
        for m in col_of:
            mt = metrics(y[mask], pt[col_of[m]].to_numpy()[mask])
            nov.append({"bucket": name, "sim_range": f"{sim[mask].min():.2f}-{sim[mask].max():.2f}",
                        "n": int(mask.sum()), "phishing_share": round(float(y[mask].mean()), 3), "model": m,
                        "accuracy": mt["accuracy"], "recall_phishing": mt["recall_phishing"],
                        "precision_phishing": mt["precision_phishing"], "f1_phishing": mt["f1_phishing"],
                        "FP": mt["FP"], "FN": mt["FN"]})
    nov = pd.DataFrame(nov)
    nov.to_csv(C.TABLES / "novelty_analysis.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [b[0].split(" (")[0] for b in bins]
    w = 0.26
    for i, (m, col) in enumerate(((LR, "#4C78A8"), (SHALLOW, "#F58518"), (DEEP, "#54A24B"))):
        vals = nov[nov.model == m]["f1_phishing"].to_numpy()
        x = np.arange(3) + (i - 1) * w
        ax.bar(x, vals, w, color=col, label=m)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.002, f"{v:.3f}", ha="center", fontsize=7)
    ax.set_xticks(range(3), [f"{l}\n(cosine {r})" for l, r in
                             zip(labels, nov.drop_duplicates("bucket")["sim_range"])])
    ax.set_xlabel("max cosine similarity of the test email to any training email (thirds)")
    ax.set_ylim(nov.f1_phishing.min() - 0.03, 1.005)
    ax.set_ylabel("F1 (phishing)")
    ax.set_title("Performance vs. similarity of test email to training data")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "novelty_analysis.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 250)
    print(overlap.to_string(index=False))
    print(pd.DataFrame(length_rows).to_string(index=False))
    print(leak.to_string(index=False))
    print(nov.round(4).to_string(index=False))
    print(err.groupby(["model", "error_type"]).size())


if __name__ == "__main__":
    main()

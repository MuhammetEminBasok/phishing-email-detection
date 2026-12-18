"""Classify new emails with the saved models.

    python -m src.predict "Dear customer, your account has been suspended. Click here to verify..."
"""
import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib  # noqa: E402

from . import config as C  # noqa: E402
from .data_prep import clean_text  # noqa: E402
from .models import make_mlp, predict_proba_mlp  # noqa: E402


def load_models():
    vec = joblib.load(C.MODELS_DIR / "tfidf_vectorizer.joblib")
    models = {"Logistic Regression": joblib.load(C.MODELS_DIR / "logreg.joblib")}
    selected = json.load(open(C.MODELS_DIR / "selected_mlp_seeds.json"))
    for name, hidden in C.MLP_CONFIGS.items():
        m = make_mlp(len(vec.vocabulary_), hidden, selected[name]["seed"], selected[name]["learning_rate"])
        m.load_weights(C.MODELS_DIR / f"{name.split(' ')[0].lower()}_mlp_best.weights.h5")
        models[name] = m
    return vec, models


def main(texts):
    vec, models = load_models()
    X = vec.transform([clean_text(t) for t in texts])
    for name, model in models.items():
        p = model.predict_proba(X)[:, 1] if name == "Logistic Regression" else predict_proba_mlp(model, X)
        for t, pi in zip(texts, p):
            label = "PHISHING" if pi >= C.THRESHOLD else "safe"
            print(f"{name:24s} p(phishing)={pi:.3f} -> {label:8s} | {t[:60]!r}")


if __name__ == "__main__":
    main(sys.argv[1:] or [
        "Your account has been suspended. Verify your password immediately at http://secure-login.example.com",
        "Hi team, attached are the minutes from Tuesday's meeting. Let me know if I missed anything.",
    ])


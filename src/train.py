"""Step 4: train Logistic Regression and the two MLPs on identical TF-IDF features/splits.

Model selection uses the VALIDATION split only. The test split is only passed
through the fitted models to store probabilities; all metrics are computed later
in evaluate.py.
"""
import json
import time

import joblib
import keras
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, log_loss
from sklearn.utils.class_weight import compute_class_weight

from . import config as C
from .features import build_features, load_splits
from .models import SparseBatches, make_logreg, make_mlp, predict_proba_mlp


def main():
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    C.TABLES.mkdir(parents=True, exist_ok=True)
    splits = load_splits()
    vec, X, y = build_features(splits)
    print({s: X[s].shape for s in X})
    joblib.dump(vec, C.MODELS_DIR / "tfidf_vectorizer.joblib", compress=3)

    # leakage sanity checks
    sets = {s: set(splits[s]["text"]) for s in splits}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) \
        and not (sets["val"] & sets["test"]), "identical email found in two splits"

    probs = {"val": {}, "test": {}}
    runs = []

    # ---------------- Logistic Regression: choose C on validation ----------------
    grid = []
    for c in C.LR_C_GRID:
        t0 = time.perf_counter()
        lr = make_logreg(c).fit(X["train"], y["train"])
        dt = time.perf_counter() - t0
        p = lr.predict_proba(X["val"])[:, 1]
        grid.append({"C": c, "val_log_loss": log_loss(y["val"], p),
                     "val_pr_auc": average_precision_score(y["val"], p),
                     "val_f1_phishing": f1_score(y["val"], p >= C.THRESHOLD), "train_time_s": dt})
    grid = pd.DataFrame(grid)
    grid.to_csv(C.TABLES / "logreg_c_selection.csv", index=False)
    print(grid.to_string(index=False))
    best_c = float(grid.sort_values(["val_pr_auc", "val_f1_phishing"], ascending=False).iloc[0]["C"])
    t0 = time.perf_counter()
    lr = make_logreg(best_c).fit(X["train"], y["train"])
    lr_time = time.perf_counter() - t0
    joblib.dump(lr, C.MODELS_DIR / "logreg.joblib", compress=3)
    name = "Logistic Regression"
    probs["val"][name] = lr.predict_proba(X["val"])[:, 1]
    probs["test"][name] = lr.predict_proba(X["test"])[:, 1]
    runs.append({"model": name, "seed": C.SEED, "train_time_s": lr_time, "epochs_run": None,
                 "best_epoch": None, "val_loss": log_loss(y["val"], probs["val"][name]),
                 "trainable_params": X["train"].shape[1] + 1, "hyperparams": f"C={best_c}"})

    # ---------------- MLPs: 5 seeds each ----------------
    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y["train"]) \
        if C.USE_CLASS_WEIGHTS else np.array([1.0, 1.0])
    sw_train = cw[y["train"]]
    sw_val = cw[y["val"]]
    def fit_mlp(hidden, seed, lr_rate):
        model = make_mlp(X["train"].shape[1], hidden, seed, lr_rate)
        es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=C.PATIENCE,
                                           restore_best_weights=True)
        t0 = time.perf_counter()
        h = model.fit(
            SparseBatches(X["train"], y["train"], shuffle=True, seed=seed, sample_weight=sw_train),
            validation_data=SparseBatches(X["val"], y["val"], batch_size=1024, sample_weight=sw_val),
            epochs=C.MAX_EPOCHS, callbacks=[es], verbose=0,
        )
        hist = {k: [float(v) for v in vals] for k, vals in h.history.items()}
        return model, hist, time.perf_counter() - t0

    # ---- learning-rate selection on the validation set (base seed only) ----
    lr_sel, chosen_lr = [], {}
    for name, hidden in C.MLP_CONFIGS.items():
        for lr_rate in C.MLP_LR_GRID:
            _, hist, dt = fit_mlp(hidden, C.SEED, lr_rate)
            lr_sel.append({"model": name, "learning_rate": lr_rate, "epochs_run": len(hist["loss"]),
                           "best_epoch": int(np.argmin(hist["val_loss"])) + 1,
                           "best_val_loss": min(hist["val_loss"]),
                           "val_pr_auc_at_best": hist["val_pr_auc"][int(np.argmin(hist["val_loss"]))],
                           "train_time_s": dt})
            print(lr_sel[-1])
        g = [r for r in lr_sel if r["model"] == name]
        chosen_lr[name] = min(g, key=lambda r: r["best_val_loss"])["learning_rate"]
    pd.DataFrame(lr_sel).to_csv(C.TABLES / "mlp_learning_rate_selection.csv", index=False)
    print("chosen learning rates:", chosen_lr)

    # ---- final MLP runs: 5 seeds per configuration ----
    histories = {}
    best = {}
    for name, hidden in C.MLP_CONFIGS.items():
        for seed in C.MLP_SEEDS:
            model, hist, dt = fit_mlp(hidden, seed, chosen_lr[name])
            key = f"{name} | seed {seed}"
            probs["val"][key] = predict_proba_mlp(model, X["val"])
            probs["test"][key] = predict_proba_mlp(model, X["test"])
            histories[key] = hist
            best_epoch = int(np.argmin(hist["val_loss"])) + 1
            runs.append({"model": name, "seed": seed, "train_time_s": dt,
                         "epochs_run": len(hist["loss"]), "best_epoch": best_epoch,
                         "val_loss": float(min(hist["val_loss"])),
                         "trainable_params": int(model.count_params()),
                         "hyperparams": f"hidden={hidden}, dropout={C.DROPOUT}, lr={chosen_lr[name]}, "
                                        f"batch={C.BATCH_SIZE}"})
            print(f"{key}: {len(hist['loss'])} epochs, best={best_epoch}, "
                  f"val_loss={min(hist['val_loss']):.4f}, {dt:.1f}s")
            # keep only the run with the lowest validation loss per configuration
            # (weights copied into a fresh model so optimizer state is not stored)
            if name not in best or min(hist["val_loss"]) < best[name][0]:
                best[name] = (min(hist["val_loss"]), seed, chosen_lr[name])
                clean = make_mlp(X["train"].shape[1], hidden, seed, chosen_lr[name])
                clean.set_weights(model.get_weights())
                clean.save_weights(C.MODELS_DIR / f"{name.split(' ')[0].lower()}_mlp_best.weights.h5")
    with open(C.MODELS_DIR / "selected_mlp_seeds.json", "w") as f:
        json.dump({k: {"seed": v[1], "val_loss": v[0], "learning_rate": v[2]} for k, v in best.items()}, f, indent=2)
    runs = pd.DataFrame(runs)
    runs.to_csv(C.TABLES / "training_runs.csv", index=False)
    with open(C.RESULTS / "histories.json", "w") as f:
        json.dump(histories, f)
    for s in ("val", "test"):
        out = pd.DataFrame(probs[s])
        out.insert(0, "label", y[s])
        out.to_csv(C.RESULTS / f"probabilities_{s}.csv", index=False)
    print(runs.to_string(index=False))


if __name__ == "__main__":
    main()



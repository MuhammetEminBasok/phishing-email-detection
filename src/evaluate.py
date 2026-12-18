"""Step 5: evaluation on the held-out TEST split (first and only time it is scored).

* Accuracy, precision / recall / F1 for the phishing class, safe-class recall,
  macro F1, ROC-AUC, PR-AUC, confusion matrices (FP / FN counts)
* MLPs: mean +/- std over 5 seeds; the run with the lowest validation loss is the
  "selected" model used for plots and significance tests (chosen on validation only)
* Is the deeper MLP meaningfully better? -> exact McNemar tests + paired bootstrap
  95% CIs of metric differences
* Threshold analysis (threshold chosen on validation, applied to test)
* Loss curves, ROC / PR curves, computational cost
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from . import config as C

LR = "Logistic Regression"
SHALLOW, DEEP = list(C.MLP_CONFIGS)
COLORS = {LR: "#4C78A8", SHALLOW: "#F58518", DEEP: "#54A24B"}
N_BOOT = 2000


def metrics(y, p, thr=C.THRESHOLD):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, yhat),
        "precision_phishing": precision_score(y, yhat, zero_division=0),
        "recall_phishing": recall_score(y, yhat),
        "f1_phishing": f1_score(y, yhat),
        "recall_safe": tn / (tn + fp),
        "macro_f1": f1_score(y, yhat, average="macro"),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def mcnemar_exact(y, p_a, p_b, thr=C.THRESHOLD):
    a_ok = (p_a >= thr).astype(int) == y
    b_ok = (p_b >= thr).astype(int) == y
    b = int(np.sum(a_ok & ~b_ok))   # A right, B wrong
    c = int(np.sum(~a_ok & b_ok))   # A wrong, B right
    pval = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return b, c, pval


def paired_bootstrap(y, p_a, p_b, rng):
    """95% CI of metric(B) - metric(A) using the same resampled test emails."""
    n = len(y)
    out = {"f1_phishing": [], "recall_phishing": [], "precision_phishing": [], "pr_auc": []}
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        ma, mb = metrics(y[i], p_a[i]), metrics(y[i], p_b[i])
        for k in out:
            out[k].append(mb[k] - ma[k])
    return {k: (np.mean(v), np.percentile(v, 2.5), np.percentile(v, 97.5)) for k, v in out.items()}


def fmt(m, s, n_runs):
    return f"{m:.4f} ± {s:.4f}" if n_runs > 1 else f"{m:.4f}"


def main():
    pv = pd.read_csv(C.RESULTS / "probabilities_val.csv")
    pt = pd.read_csv(C.RESULTS / "probabilities_test.csv")
    runs = pd.read_csv(C.TABLES / "training_runs.csv")
    hist = json.load(open(C.RESULTS / "histories.json"))
    selected = json.load(open(C.MODELS_DIR / "selected_mlp_seeds.json"))
    yv, yt = pv.pop("label").to_numpy(), pt.pop("label").to_numpy()

    col_of = {LR: LR, SHALLOW: f"{SHALLOW} | seed {selected[SHALLOW]['seed']}",
              DEEP: f"{DEEP} | seed {selected[DEEP]['seed']}"}

    # ---------- per-run metrics (val + test) ----------
    rows = []
    for split, P, y in (("val", pv, yv), ("test", pt, yt)):
        for col in P.columns:
            model = col.split(" | ")[0]
            seed = int(col.split("seed ")[1]) if "seed" in col else C.SEED
            rows.append({"split": split, "model": model, "seed": seed, **metrics(y, P[col].to_numpy())})
    per_run = pd.DataFrame(rows)
    per_run.to_csv(C.TABLES / "metrics_per_run.csv", index=False)

    # ---------- summary: mean +/- std over seeds ----------
    keys = ["accuracy", "precision_phishing", "recall_phishing", "f1_phishing", "recall_safe",
            "macro_f1", "roc_auc", "pr_auc", "FP", "FN"]
    summ = []
    for split in ("val", "test"):
        for model in (LR, SHALLOW, DEEP):
            g = per_run[(per_run.split == split) & (per_run.model == model)]
            r = {"split": split, "model": model, "n_runs": len(g)}
            for k in keys:
                r[k] = fmt(g[k].mean(), g[k].std(ddof=0), len(g))
            summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(C.TABLES / "metrics_summary_mean_std.csv", index=False)

    # ---------- selected models on test ----------
    sel = pd.DataFrame([{"model": m, "run": col_of[m], **metrics(yt, pt[col_of[m]].to_numpy())}
                        for m in (LR, SHALLOW, DEEP)])
    sel.to_csv(C.TABLES / "test_metrics_selected_models.csv", index=False)

    # ---------- computational cost ----------
    comp = (runs.groupby("model", sort=False)
                .agg(trainable_params=("trainable_params", "first"),
                     train_time_s_mean=("train_time_s", "mean"),
                     train_time_s_std=("train_time_s", "std"),
                     epochs_run_mean=("epochs_run", "mean"),
                     best_epoch_mean=("best_epoch", "mean"))
                .reindex([LR, SHALLOW, DEEP]).round(2))
    comp.to_csv(C.TABLES / "computational_cost.csv")

    # ---------- significance: McNemar + paired bootstrap ----------
    rng = np.random.default_rng(C.SEED)
    sig = []
    for a, b in ((LR, SHALLOW), (LR, DEEP), (SHALLOW, DEEP)):
        pa, pb = pt[col_of[a]].to_numpy(), pt[col_of[b]].to_numpy()
        n_a, n_b, pval = mcnemar_exact(yt, pa, pb)
        bs = paired_bootstrap(yt, pa, pb, rng)
        r = {"comparison": f"{b} vs {a}", f"only_A_correct": n_a, "only_B_correct": n_b,
             "mcnemar_exact_p": pval}
        for k, (m, lo, hi) in bs.items():
            r[f"delta_{k}"] = f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"
        sig.append(r)
    sig = pd.DataFrame(sig)
    sig.to_csv(C.TABLES / "significance_tests.csv", index=False)

    # ---------- threshold analysis (choose on val, apply to test) ----------
    thr_rows = []
    for m in (LR, SHALLOW, DEEP):
        p_val, p_te = pv[col_of[m]].to_numpy(), pt[col_of[m]].to_numpy()
        prec, rec, thr = precision_recall_curve(yv, p_val)
        f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
        choices = {"default 0.5": 0.5, "max F1 on val": float(thr[np.argmax(f1s)])}
        for target in (0.98, 0.99):
            ok = np.where(rec[:-1] >= target)[0]
            choices[f"recall>={target} on val"] = float(thr[ok[-1]]) if len(ok) else 0.0
        for rule, t in choices.items():
            mt = metrics(yt, p_te, t)
            thr_rows.append({"model": m, "rule": rule, "threshold": round(t, 4),
                             "test_precision": mt["precision_phishing"], "test_recall": mt["recall_phishing"],
                             "test_f1": mt["f1_phishing"], "test_FP": mt["FP"], "test_FN": mt["FN"]})
    thr_df = pd.DataFrame(thr_rows)
    thr_df.to_csv(C.TABLES / "threshold_analysis.csv", index=False)

    # =================== figures ===================
    # confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, m in zip(axes, (LR, SHALLOW, DEEP)):
        cm = confusion_matrix(yt, (pt[col_of[m]] >= C.THRESHOLD).astype(int))
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v}\n({v / cm[i].sum():.1%})", ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black", fontsize=11)
        ax.set_xticks([0, 1], C.CLASS_NAMES)
        ax.set_yticks([0, 1], C.CLASS_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(m)
    fig.suptitle("Test-set confusion matrices (threshold 0.5)")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # ROC + PR curves
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for m in (LR, SHALLOW, DEEP):
        p = pt[col_of[m]].to_numpy()
        fpr, tpr, _ = roc_curve(yt, p)
        ax[0].plot(fpr, tpr, color=COLORS[m], label=f"{m} (AUC={roc_auc_score(yt, p):.4f})")
        pr, rc, _ = precision_recall_curve(yt, p)
        ax[1].plot(rc, pr, color=COLORS[m], label=f"{m} (AP={average_precision_score(yt, p):.4f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curve (test)")
    ax[1].axhline(yt.mean(), color="k", ls="--", lw=0.8, label=f"chance (={yt.mean():.3f})")
    ax[1].set(xlabel="Recall (phishing)", ylabel="Precision (phishing)", title="Precision-Recall curve (test)")
    for a in ax:
        a.legend(loc="lower right" if a is ax[0] else "lower left", fontsize=9)
        a.grid(alpha=0.3)
    # zoomed insets
    for a, xlim, ylim in ((ax[0], (0, 0.1), (0.9, 1.0)), (ax[1], (0.9, 1.0), (0.9, 1.0))):
        ins = a.inset_axes([0.45, 0.35, 0.5, 0.4] if a is ax[0] else [0.1, 0.35, 0.5, 0.4])
        for m in (LR, SHALLOW, DEEP):
            p = pt[col_of[m]].to_numpy()
            if a is ax[0]:
                fpr, tpr, _ = roc_curve(yt, p)
                ins.plot(fpr, tpr, color=COLORS[m])
            else:
                pr, rc, _ = precision_recall_curve(yt, p)
                ins.plot(rc, pr, color=COLORS[m])
        ins.set_xlim(*xlim)
        ins.set_ylim(*ylim)
        ins.tick_params(labelsize=7)
        ins.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # loss curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, m in zip(axes, (SHALLOW, DEEP)):
        for key, h in hist.items():
            if not key.startswith(m):
                continue
            seed = key.split("seed ")[1]
            ep = np.arange(1, len(h["loss"]) + 1)
            bold = seed == str(selected[m]["seed"])
            ax.plot(ep, h["loss"], color="#4C78A8", alpha=1 if bold else 0.3, lw=2 if bold else 1)
            ax.plot(ep, h["val_loss"], color="#E45756", alpha=1 if bold else 0.3, lw=2 if bold else 1)
        ax.plot([], [], color="#4C78A8", label="training loss")
        ax.plot([], [], color="#E45756", label="validation loss")
        ax.set(title=f"{m}\n(5 seeds; bold = selected seed {selected[m]['seed']})",
               xlabel="epoch", ylabel="weighted binary cross-entropy")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "loss_curves.png", dpi=150)
    plt.close(fig)

    # metric comparison bar chart (mean +/- std over seeds)
    show = ["accuracy", "precision_phishing", "recall_phishing", "f1_phishing", "pr_auc"]
    t = per_run[per_run.split == "test"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    w = 0.26
    for i, m in enumerate((LR, SHALLOW, DEEP)):
        g = t[t.model == m]
        means, stds = g[show].mean(), g[show].std(ddof=0).fillna(0)
        x = np.arange(len(show)) + (i - 1) * w
        ax.bar(x, means, w, yerr=stds, capsize=3, color=COLORS[m], label=m)
        for xi, v, s in zip(x, means, stds):
            ax.text(xi, v + s + 0.0015, f"{v:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(np.arange(len(show)), ["Accuracy", "Precision\n(phishing)", "Recall\n(phishing)",
                                         "F1\n(phishing)", "PR-AUC"])
    lo = t[show].min().min()
    ax.set_ylim(max(0, lo - 0.03), 1.01)
    ax.set_title("Test-set performance (MLPs: mean ± std over 5 seeds)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "metric_comparison.png", dpi=150)
    plt.close(fig)

    # precision / recall vs threshold (validation) for the selected deep MLP and LR
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m, ls in ((LR, "-"), (DEEP, "--")):
        pr, rc, th = precision_recall_curve(yv, pv[col_of[m]])
        ax.plot(th, pr[:-1], ls, color="#4C78A8", label=f"precision – {m}")
        ax.plot(th, rc[:-1], ls, color="#E45756", label=f"recall – {m}")
    ax.axvline(0.5, color="k", lw=0.8)
    ax.set(xlabel="decision threshold", ylabel="score", title="Precision / recall vs threshold (validation)",
           ylim=(0.8, 1.005))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "threshold_tradeoff.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(summ.to_string(index=False))
    print(sel.round(4).to_string(index=False))
    print(comp.to_string())
    print(sig.to_string(index=False))
    print(thr_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()


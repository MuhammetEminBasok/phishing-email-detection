"""Reproduce the whole experiment:  python run_all.py

1. data_prep       cleaning, de-duplication (exact + near), stratified 70/15/15 split
2. train           TF-IDF (train-only fit), Logistic Regression, 2 MLPs x 5 seeds
3. evaluate        test metrics, ROC/PR, confusion matrices, McNemar, bootstrap, thresholds
4. error_analysis  FP/FN analysis, LR terms, novelty (unseen-content proxy), leakage check
"""
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from src import data_prep, error_analysis, evaluate, train  # noqa: E402

if __name__ == "__main__":
    for name, step in (("data_prep", data_prep), ("train", train),
                       ("evaluate", evaluate), ("error_analysis", error_analysis)):
        t0 = time.perf_counter()
        print(f"\n===== {name} =====")
        step.main()
        print(f"[{name} finished in {time.perf_counter() - t0:.1f}s]")

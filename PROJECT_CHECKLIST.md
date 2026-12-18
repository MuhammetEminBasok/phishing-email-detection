# Project checklist: proposal, instructor feedback and course requirements

✅ = done and verified in the reported run. Each row says where the evidence is.
**Code repository:** <https://github.com/MuhammetEminBasok/phishing-email-detection>
**Remaining, outside the scope of this package:** prepare the poster.

## A. Instructor feedback on the proposal

| # | Instructor comment | Status | How it was addressed / where |
|---|---|---|---|
| 1 | Fix the inconsistency between the ANN architectures in the model and comparison sections | ✅ | One definition is used everywhere: **Shallow MLP 128-64** and **Deep MLP 128-64-32** (`src/config.py → MLP_CONFIGS`, REPORT §3, README). |
| 2 | Identify duplicate **and near-duplicate** emails **before** splitting | ✅ | `src/data_prep.py`: exact duplicates after normalisation (585 removed); near-duplicates with cosine ≥ 0.90 in two TF-IDF views (2,405 removed, 1,073 groups); groups with conflicting labels are dropped; all of this happens before the split. Leakage check: only 4 / 2,265 test emails have a train email with cosine ≥ 0.90 (max 0.911). Before view B was added, there were 216 (REPORT §2.1, `cleaning_log.csv`, `train_test_similarity.csv`). |
| 3 | Fit TF-IDF on training data only | ✅ | `src/features.py`: `fit_transform(train)`, `transform(val/test)`. The same applies to class weights (computed from train labels only). |
| 4 | Examine precision, recall and the confusion matrix carefully, **especially for the phishing class**; different costs of FN vs FP | ✅ | Phishing-class precision/recall/F1 plus safe-class recall, confusion matrices, FP/FN counts per model, a threshold analysis for target recall ≥ 0.98 / 0.99 (thresholds chosen on validation), and FP/FN case study (REPORT §4.1, §4.2, §4.6, §5; `threshold_analysis.csv`, `misclassified_test_emails.csv`). |
| 5 | Consider reporting ROC-AUC or PR-AUC | ✅ | Both reported for every model and seed; ROC and PR curves with zoomed insets (`roc_pr_curves.png`, REPORT §4.2). |
| 6 | Evaluate whether the deeper MLP gives **meaningful** improvements over Logistic Regression | ✅ | 5 seeds per MLP (mean ± std), exact McNemar tests, paired-bootstrap 95% CIs of ΔF1 / Δrecall / Δprecision / ΔPR-AUC. Conclusion: no significant improvement (REPORT §4.3, `significance_tests.csv`). |
| 7 | Discuss how dataset characteristics and evolving phishing techniques limit performance on unseen emails | ✅ | Novelty analysis (performance by similarity to training data; F1 drops to about 0.94 on the most novel third), shortcut features (years, corpus names) found through LR coefficients, broad "phishing" label, old data, text-only features (REPORT §5, §7). |

## B. Proposal commitments

| Proposal item | Status | Where |
|---|---|---|
| Kaggle Phishing Email Detection dataset, column `Email Text`, labels Safe = 0 / Phishing = 1 | ✅ | `data/Phishing_Email.csv`, `config.LABEL_MAP` |
| Inspect missing values, duplicates, class distribution | ✅ | `data_overview.csv`, `cleaning_log.csv`, `class_distribution.csv/png` |
| Lowercasing and whitespace cleaning | ✅ | `data_prep.clean_text` |
| TF-IDF features as input for all models | ✅ | `features.py`; identical 20,000-dim features for all three models |
| Stratified 70 / 15 / 15 split, same partitions for all models | ✅ | `data/clean_split.csv` (`split` column); class share 32.6% in every split |
| Validation for model selection / training adjustments; test unseen until final evaluation | ✅ | C (LR), learning rate (MLPs), early stopping and selected seed use validation only; test is scored once in `evaluate.py` |
| ANN 1: two hidden Dense layers 128, 64, ReLU | ✅ | `models.make_mlp`, `MLP_CONFIGS` |
| ANN 2: three hidden Dense layers 128, 64, 32, ReLU | ✅ | same |
| Conventional ML: Logistic Regression | ✅ | `models.make_logreg` |
| Accuracy, Precision, Recall, F1, Confusion matrix | ✅ | `metrics_*.csv`, `confusion_matrices.png` |
| Analyse false positives and false negatives | ✅ | `misclassified_test_emails.csv`, `error_overlap.csv`, `error_length.csv`, REPORT §5 |
| Training / validation loss curves for the ANNs | ✅ | `loss_curves.png` (all 5 seeds, selected seed in bold) |
| Compare computational requirements | ✅ | `computational_cost.csv` (parameters, training time, epochs) |
| Discuss class imbalance, duplicates, dataset bias, unseen phishing strategies, overfitting | ✅ | REPORT §4.5 (overfitting), §6, §7 |

## C. Course requirements (progress report form)

| Requirement | Status |
|---|---|
| At least two ANN configurations and one conventional ML model | ✅ 2 MLPs + Logistic Regression |
| Same train/validation/test split for all models | ✅ one `clean_split.csv`, used by every model |
| Suitable metrics for all models | ✅ the same metric function for all models |
| Preprocessing fitted on training data only | ✅ TF-IDF and class weights use train only; de-duplication is label-agnostic and done before splitting |
| Explain architecture differences, results and limitations | ✅ REPORT §3, §4, §6, §7 |

## D. Final-evaluation rubric: where to find the evidence

| Rubric criterion | Evidence |
|---|---|
| Problem definition & motivation (10) | REPORT §1 |
| Data & preprocessing (15) | REPORT §2, `cleaning_log.csv`, leakage check |
| ANN design & technical correctness (20) | REPORT §3, `models.py`, `train.py`, learning-rate selection table |
| Experimental design & evaluation (20) | REPORT §4, 5 seeds, McNemar, bootstrap, threshold analysis |
| Results, interpretation & limitations (15) | REPORT §4–§7, error and novelty analysis |
| Code quality & reproducibility (10) | modular `src/`, `config.py`, `run_all.py`, `requirements.txt`, fixed seeds, README |
| Final report / presentation (10) | REPORT.md and 8 figures in `results/figures/`. **Poster: to be prepared.** |

## E. Verification performed on the final run

* `run_all.py` completed with exit code 0. The console output is in `results/run_log.txt`.
* Re-running `data_prep.py` produces a byte-identical `clean_split.csv` (deterministic).
* Assertion in `train.py`: no identical email in two splits.
* Train/test cosine similarity in the model's TF-IDF space: max 0.911, median 0.35.
* `python -m src.predict` loads the saved vectorizer, LR model and best MLP weights and
  classifies example emails correctly.
* Every number in REPORT.md was checked against the CSV files in `results/tables/`.

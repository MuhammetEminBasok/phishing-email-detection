# Phishing Email Detection Using Artificial Neural Networks and Conventional Machine Learning

**Muhammet Emin Başok** (22290514). Final project report.

All numbers below come from `python run_all.py`. Each number links to a CSV in
`results/tables/` or a figure in `results/figures/`.

---

## 1. Problem and objective

Phishing emails try to trick users into revealing credentials, paying money or opening
malicious content. The goal is to **classify an email as Safe (0) or Phishing (1) from
its text**. The project answers three questions:

1. How well do two Multilayer Perceptron (MLP) configurations of different depth perform
   on TF-IDF features?
2. Does the **deeper MLP improve meaningfully** over the shallower MLP and over a
   conventional **Logistic Regression** baseline?
3. What errors do the models make (false positives vs. false negatives), and how well can
   we expect them to generalise to previously unseen phishing emails?

## 2. Data

**Source:** Kaggle, *Phishing Email Detection*, <https://www.kaggle.com/datasets/subhajournal/phishingemails>.
The input is the column `Email Text`. The target is `Email Type` (`Safe Email` → 0,
`Phishing Email` → 1).

| Raw dataset | value |
|---|---|
| rows | 18,650 |
| safe / phishing | 11,322 / 7,328 (39.3% phishing) |
| missing texts | 16 |
| exact duplicate texts | 1,112 |
| median / max length | 880 / 17,036,692 characters |

### 2.1 Cleaning and de-duplication (before splitting)

The instructor asked that duplicate and near-duplicate emails be identified **before**
splitting. Every step is logged in `results/tables/cleaning_log.csv`.

| Step | Removed | Remaining |
|---|---:|---:|
| missing text / label | 16 | 18,634 |
| malformed / extreme length (> 100,000 chars)¹ | 6 | 18,628 |
| empty / near-empty text (< 5 chars) | 5 | 18,623 |
| placeholder text `"empty"` (no email body)² | 533 | 18,090 |
| exact duplicates after normalisation (keep one) | 585 | 17,505 |
| near-duplicate groups with conflicting labels | 0 | 17,505 |
| **near-duplicates, cosine ≥ 0.90 (keep one per group)** | **2,405** | **15,100** |

¹ One record is a broken CSV row of 17 million characters that contains many other
emails. ² 533 rows contain only the word `empty`. They are labelled 335× phishing and
198× safe, so they carry no information.

**Text cleaning:** lower-casing and collapsing whitespace, as promised in the proposal.

**Near-duplicate detection.** Two emails are linked when their TF-IDF cosine similarity
is ≥ 0.90 in **either** of two views:

* **View A**: all unigrams (English stop words removed). Catches copies with small edits (2,500 pairs).
* **View B**: the same settings as the modelling TF-IDF. This view ignores one-off
  tokens such as dates, URLs, IDs and random "salt" words (10,554 pairs).

Each connected group (1,073 groups; largest 131 emails) keeps a single email. These
vectorizers are used only to find duplicates and are then discarded.

*Why view B was needed.* With view A alone, **216 test emails still had a near-identical
training email** (cosine ≥ 0.90 in the model's feature space, maximum 1.00). Examples were
automated Enron scheduling reports that differ only in the date or hour, and the same
spam template re-sent with a different subject line. Such pairs inflate test scores.
With both views, only 4 test emails are ≥ 0.90 (maximum 0.911, median 0.35;
`train_test_similarity.csv`). These 4 come from the small vocabulary difference between
the all-data de-duplication vectorizer and the train-only modelling vectorizer.

### 2.2 Split

Stratified **70 / 15 / 15** split with seed 42:

| split | safe | phishing | total | phishing % |
|---|---:|---:|---:|---:|
| train | 7,125 | 3,445 | 10,570 | 32.6 |
| validation | 1,527 | 738 | 2,265 | 32.6 |
| test | 1,527 | 738 | 2,265 | 32.6 |

`train.py` asserts that no identical email appears in two splits. The **test split was
used once**, for the final evaluation. All model selection used the validation split.

![class distribution](results/figures/class_distribution.png)

### 2.3 Features

TF-IDF on word uni- and bi-grams with these settings: top 20,000 terms, `min_df=2`,
`max_df=0.95`, sublinear tf, L2 normalisation. The vectorizer is **fitted on the
training split only**; validation and test are only transformed (`src/features.py`).
All three models receive exactly the same 20,000-dimensional sparse vectors.

## 3. Models

| | Logistic Regression | ANN 1: Shallow MLP | ANN 2: Deeper MLP |
|---|---|---|---|
| hidden layers | none (linear) | Dense 128 ReLU → Dense 64 ReLU | Dense 128 ReLU → Dense 64 ReLU → Dense 32 ReLU |
| output | sigmoid | Dense 1 sigmoid | Dense 1 sigmoid |
| regularisation | L2, C chosen on validation | Dropout 0.3 after each hidden layer + early stopping | same |
| trainable parameters | 20,001 | 2,568,449 | 2,570,497 |

The architectures are the corrected versions requested in the instructor feedback:
128-64 and 128-64-32 everywhere.

**Shared training choices**

* **Class imbalance** (about 2:1 safe:phishing): balanced class weights for all three
  models, so that errors on the minority (phishing) class are not cheap.
* **Logistic Regression**: liblinear solver. `C ∈ {0.01 … 10,000}` was chosen by
  validation PR-AUC. Result: **C = 100** (`logreg_c_selection.csv`).
* **MLPs**: Keras 3 / TensorFlow, Adam, batch 64, binary cross-entropy, at most 50
  epochs, early stopping on validation loss (patience 3, best weights restored). The
  sparse TF-IDF matrix is densified one batch at a time.
* **Learning rate** was chosen on validation from {1e-3, 3e-4, 1e-4}
  (`mlp_learning_rate_selection.csv`). With 1e-3 both networks reached their best
  validation loss after only 1–2 epochs and then overfitted. **1e-4** gave the lowest
  validation loss for both networks (0.0594 shallow, 0.0613 deep).
* **Seeds:** each MLP was trained with **5 seeds** (42, 7, 123, 2024, 31337). Results
  are reported as mean ± std. For confusion matrices, curves and significance tests, the
  seed with the lowest *validation* loss is used (shallow: 2024, deep: 42).

## 4. Results (test split, n = 2,265; 738 phishing)

### 4.1 Main metrics (threshold 0.5)

Source: `metrics_summary_mean_std.csv`. "Phishing" metrics treat phishing as the positive class.

| Model | Accuracy | Precision (phish) | Recall (phish) | F1 (phish) | Recall (safe) | ROC-AUC | PR-AUC | FP | FN |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.9828 | **0.9679** | 0.9797 | 0.9737 | **0.9843** | 0.9980 | 0.9956 | **24** | 15 |
| Shallow MLP (128-64) | **0.9835 ± 0.0002** | 0.9664 ± 0.0005 | 0.9835 ± 0.0005 | **0.9749 ± 0.0003** | 0.9835 ± 0.0003 | **0.9982 ± 0.0001** | **0.9960 ± 0.0002** | 25.2 ± 0.4 | 12.2 ± 0.4 |
| Deep MLP (128-64-32) | 0.9830 ± 0.0005 | 0.9642 ± 0.0032 | **0.9843 ± 0.0032** | 0.9741 ± 0.0007 | 0.9823 ± 0.0017 | 0.9976 ± 0.0002 | 0.9937 ± 0.0014 | 27.0 ± 2.6 | **11.6 ± 2.3** |

Validation scores (`metrics_summary_mean_std.csv`, split = val) are almost the same
(F1 0.9744 / 0.9732 / 0.9727). This means the test result is not a lucky split.

![metric comparison](results/figures/metric_comparison.png)

### 4.2 Confusion matrices, ROC and PR curves

![confusion matrices](results/figures/confusion_matrices.png)

* **False negatives** (missed phishing): LR 15, shallow 12, deep 13 out of 738. This is
  about 2% of phishing emails.
* **False positives** (legitimate emails flagged): LR 24, shallow 25, deep 25 out of
  1,527. This is about 1.6% of safe emails.
* The selected MLPs turn 2–3 missed phishing emails (FN) into correct detections at the
  cost of 1 extra FP (averaged over 5 seeds: about 3 fewer FN for 1–3 more FP).

![ROC and PR curves](results/figures/roc_pr_curves.png)

All ROC-AUC values are ≥ 0.997 and all PR-AUC values are ≥ 0.993. The zoomed insets show
the curves crossing several times. No model dominates the others.

### 4.3 Is the deeper network meaningfully better?

The instructor asked whether the deeper MLP gives meaningful improvements over Logistic
Regression. Two tests were run on the selected runs (`significance_tests.csv`):

* exact **McNemar** test on the test emails that the two models classify differently;
* **paired bootstrap** (2,000 resamples of the test set) 95% CI of the metric difference.

| Comparison (B vs A) | only A correct | only B correct | McNemar p | Δ F1 (95% CI) | Δ recall (95% CI) | Δ PR-AUC (95% CI) |
|---|---:|---:|---:|---|---|---|
| Shallow MLP vs LR | 3 | 5 | 0.73 | +0.0015 [−0.0020, +0.0054] | +0.0041 [−0.0014, +0.0107] | +0.0007 [−0.0004, +0.0017] |
| Deep MLP vs LR | 4 | 5 | 1.00 | +0.0008 [−0.0031, +0.0049] | +0.0027 [−0.0026, +0.0083] | −0.0013 [−0.0047, +0.0010] |
| Deep vs Shallow MLP | 2 | 1 | 1.00 | −0.0007 [−0.0029, +0.0013] | −0.0014 [−0.0042, +0.0000] | −0.0019 [−0.0046, −0.0003] |

**Answer: no.** The models disagree on only 3–9 of 2,265 test emails. None of the
accuracy, F1 or recall differences is statistically significant, and every confidence
interval includes 0. The only significant difference is in the wrong direction: the
deeper MLP has a slightly *lower* PR-AUC than the shallow one. It also varies more across
seeds (std of precision 0.0032 vs 0.0005).

### 4.4 Computational cost

Source: `computational_cost.csv`. CPU timings; MLP values are means over 5 seeds.

| Model | Parameters | Training time | Epochs run (best epoch) |
|---|---:|---:|---|
| Logistic Regression | 20,001 | **0.7 s** | – |
| Shallow MLP | 2,568,449 | 44.3 ± 2.8 s | 13.8 (10.8) |
| Deep MLP | 2,570,497 | 30.1 ± 2.5 s | 9.2 (6.2) |

The MLPs need about 128× more parameters and 40–60× more training time for the same
accuracy. Over 99% of the MLP parameters sit in the first layer (20,000 × 128). The extra
32-unit layer adds only 2,048 parameters. The deeper net trains *faster* only because it
starts overfitting earlier, so early stopping ends it sooner.

### 4.5 Loss curves (overfitting check)

![loss curves](results/figures/loss_curves.png)

Training loss keeps falling towards 0, while validation loss flattens at about 0.06 after
about 10 epochs (shallow) or about 6 epochs (deep) and then starts to rise. The networks
can memorise the training set. Early stopping, dropout and the small learning rate keep
the selected weights at the validation minimum. The deeper network reaches this point
sooner, which is consistent with its lack of benefit.

### 4.6 Decision threshold (precision vs. recall trade-off)

A missed phishing email (FN) is usually more costly than a flagged legitimate email (FP).
Thresholds were therefore **chosen on validation** and applied to test
(`threshold_analysis.csv`):

| Model | Rule (chosen on val) | Threshold | Test precision | Test recall | FP | FN |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | default | 0.50 | 0.968 | 0.980 | 24 | 15 |
| Logistic Regression | recall ≥ 0.99 on val | 0.23 | 0.937 | 0.993 | 49 | 5 |
| Shallow MLP | recall ≥ 0.99 on val | 0.20 | 0.948 | 0.995 | 40 | 4 |
| Deep MLP | recall ≥ 0.99 on val | 0.17 | 0.944 | 0.996 | 44 | 3 |

Lowering the threshold to target 99% recall cuts missed phishing emails from 12–15 to
3–5. In exchange, false alarms rise to 40–49 (about 3% of legitimate mail). This is a
deployment decision rather than a modelling one. The models' ranking ability is high
enough that the threshold matters more than the architecture.

![threshold trade-off](results/figures/threshold_tradeoff.png)

## 5. Error analysis

**Overlap** (`error_overlap.csv`): 43 test emails are misclassified by at least one model,
and **33 of them by all three**. The models therefore fail on the same, intrinsically hard
emails. Depth does not unlock a new kind of pattern.

**Length** (`error_length.csv`): false positives are **short**, with a median of about
53 words versus 160 for correctly classified emails. Examples include a forwarded
attachment ("wassup.avi"), a one-line link ("here's the fortune link"), or a short
thank-you note. False negatives are **long**, with a median of 213–303 words. Short texts
give TF-IDF very little evidence, and long newsletter-style spam dilutes the typical
phishing terms.

**Typical false negatives** (`misclassified_test_emails.csv`): spam written like a
legitimate newsletter or business offer (industry forums, product announcements),
obfuscated words ("universty d i p loma", "pharmaceuticais"), and very short requests
("could you please send the address of your agent…").

**Typical false positives:** legitimate commercial or automated mail that uses marketing
language (coupon links, subscription confirmations, newsletters), and short personal
messages with links or attachments.

**What the linear model relies on** (`top_logreg_terms.csv`):

![top terms](results/figures/top_logreg_terms.png)

The phishing indicators are expected: *your, remove, click here, free, money, viagra,
meds, software*. However, **years (2004, 2005 → phishing; 2001, 2002 → safe) and
source-specific words (enron, vince, louise, 713 [Houston area code], spamassassin)**
are also among the strongest features. The dataset is assembled from different corpora
(Enron mailbox, SpamAssassin, other spam collections) collected in different years. The
models partly learn *where and when an email was collected*, not only whether it is
phishing. This is a dataset bias and likely inflates scores compared with real
deployment.

**Novelty analysis: a proxy for unseen phishing** (`novelty_analysis.csv`). Each test
email was scored by its maximum cosine similarity to any training email. The test set was
then cut into thirds:

![novelty](results/figures/novelty_analysis.png)

| Test third (similarity to train) | LR F1 | Shallow F1 | Deep F1 | Errors (LR / Sh / Deep) |
|---|---:|---:|---:|---|
| most familiar (0.50–0.91) | 1.000 | 1.000 | 1.000 | 0 / 0 / 0 |
| medium (0.26–0.50) | 0.985 | 0.980 | 0.980 | 7 / 9 / 9 |
| **most novel (0.00–0.26)** | **0.937** | **0.945** | **0.943** | 32 / 28 / 29 |

**There are no errors on the most familiar third, and 76–82% of all errors occur on the
most novel third**, i.e. on emails that are not close to anything in the training data.
On the most novel third, F1 falls to about 0.94, and here the MLPs have a small edge over LR
(about 4 fewer errors). That edge is too small to be significant on 755 emails. This is
the best available estimate of behaviour on new phishing campaigns, and it is clearly
worse than the headline 0.97–0.98.

## 6. Discussion

* **Depth does not help.** On sparse TF-IDF input, phishing vs. safe is almost linearly
  separable. A linear model already reaches ROC-AUC 0.998. Adding a second or third hidden
  layer cannot add information that the bag-of-words representation does not contain. It
  adds variance across seeds and overfits sooner. The shallow MLP is marginally the best
  in mean F1/PR-AUC, but the difference from LR (+0.001 F1) is within noise.
* **Logistic Regression is the practical choice.** It has the same detection quality,
  trains in under a second, uses 128× fewer parameters, and is interpretable: the
  coefficient list above directly explains decisions and exposes dataset bias.
* **The phishing class matters most.** Precision and recall for phishing are both about
  0.97–0.98 at the default threshold. If missing phishing is considered worse, a
  validation-chosen threshold of about 0.2 reaches 99.3–99.6% recall at about 94–95%
  precision.

## 7. Limitations

1. **Dataset bias / shortcut features.** The classes come from different sources and
   years. Year numbers and corpus-specific names are strong predictors, so real-world
   accuracy will be lower.
2. **"Phishing" label is broad.** Many emails labelled phishing are generic spam
   (pharmacy, mortgage, software offers) rather than credential-theft phishing.
   Performance on targeted spear-phishing is not measured.
3. **Old data / evolving attacks.** The emails are mostly from about 2000–2005. Modern
   phishing uses brand impersonation, HTML/QR codes, short links, LLM-written fluent text
   and compromised legitimate accounts. The novelty analysis shows F1 dropping to about
   0.94 on dissimilar emails even within this dataset.
4. **Text-only features.** No headers, sender domain, URLs or attachments are used.
   Those are key signals in practice.
5. **Class imbalance** (about 33% phishing after cleaning) was handled with class
   weights. Real mail streams are far more imbalanced (phishing ≪ 1%), so precision in
   deployment would be lower at the same threshold.
6. **De-duplication is approximate.** The cosine threshold 0.90 is a judgement call.
   About 155 test emails still have a training email with cosine ≥ 0.80. These are
   related but not near-identical, and the novelty analysis shows they are classified
   perfectly.
7. **Limited tuning budget.** Only learning rate (MLPs) and C (LR) were tuned. The
   architectures were fixed by the proposal. A single split was used, and 5 seeds capture
   training variance but not split variance.
8. **Bag-of-words cannot read meaning.** Obfuscated words and paraphrased scams evade
   TF-IDF. Character n-grams or contextual embeddings (e.g. a fine-tuned transformer) and
   a time-based split would be natural next steps.

## 8. Conclusion

Both MLP configurations (128-64 and 128-64-32) and Logistic Regression detect phishing on
this de-duplicated dataset with about 98.3% accuracy, phishing F1 ≈ 0.974–0.975,
ROC-AUC ≈ 0.998 and PR-AUC ≈ 0.994–0.996. The deeper MLP gives **no statistically
meaningful improvement** over the shallow MLP or over Logistic Regression (McNemar
p ≥ 0.73; all bootstrap CIs of F1 include 0). It costs 128× more parameters and about 40×
more training time. The models make the same mistakes: short legitimate emails become
false positives and long or obfuscated spam becomes false negatives. Most errors (76–82%)
occur on the third of test emails least similar to the training data, where F1 drops to
about 0.94. This is the main obstacle for detecting new phishing strategies.

## Reproducibility

`python run_all.py` regenerates every table and figure (about 15 minutes on CPU). All
settings are in `src/config.py`. Seeds are fixed. Package versions are in
`requirements.txt`. The console output of the reported run is in `results/run_log.txt`.

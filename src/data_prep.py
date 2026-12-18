"""Step 1-2: load, inspect, clean, remove exact / near duplicates, stratified split.

Outputs
  data/clean_split.csv              cleaned emails with a `split` column (train/val/test)
  results/tables/data_overview.csv  dataset statistics before cleaning
  results/tables/cleaning_log.csv   how many rows each cleaning step removed
  results/tables/class_distribution.csv
  results/figures/class_distribution.png
"""
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse.csgraph import connected_components
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from . import config as C

_WS = re.compile(r"\s+")


def clean_text(t: str) -> str:
    """Basic cleaning promised in the proposal: lowercase + collapse whitespace."""
    return _WS.sub(" ", str(t).lower()).strip()


def _similar_pairs(X, threshold, chunk=1000):
    rows, cols = [], []
    for s in range(0, X.shape[0], chunk):
        sims = (X[s:s + chunk] @ X.T).tocoo()
        mask = (sims.data >= threshold) & (sims.row + s < sims.col)
        rows.append(sims.row[mask] + s)
        cols.append(sims.col[mask])
    return np.concatenate(rows), np.concatenate(cols)


def near_duplicate_groups(texts, threshold):
    """Group emails that are near-duplicates in EITHER of two TF-IDF views
    (cosine >= threshold); groups are the connected components of that graph.

    view A: all unigrams (min_df=1)  -> catches copies with small edits
    view B: same settings as the modelling TF-IDF (uni+bigrams, min_df=2, top 20k
            terms) -> emails the MODEL would see as (almost) identical. One-off tokens
            (dates, URLs, IDs, random "salt" words) are ignored, so templated emails that
            differ only in such tokens are grouped (automated Enron reports, re-sent spam)

    These vectorizers are used ONLY to detect duplicates before splitting; they are
    thrown away and never used as model input (the modelling TF-IDF is fitted on the
    training split only, see features.py).
    """
    views = {
        "A: unigrams, min_df=1": TfidfVectorizer(ngram_range=(1, 1), min_df=1, stop_words="english",
                                                 sublinear_tf=True, dtype=np.float32),
        "B: modelling TF-IDF settings": TfidfVectorizer(**C.TFIDF_PARAMS),
    }
    n = len(texts)
    all_r, all_c, counts = [], [], {}
    for name, vec in views.items():
        r, c = _similar_pairs(vec.fit_transform(texts), threshold)   # rows L2-normalised -> dot = cosine
        counts[name] = len(r)
        all_r.append(r)
        all_c.append(c)
    rows, cols = np.concatenate(all_r), np.concatenate(all_c)
    graph = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return labels, counts


def main():
    C.TABLES.mkdir(parents=True, exist_ok=True)
    C.FIGURES.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(C.DATA_RAW)
    df = df[[C.TEXT_COL, C.LABEL_COL]].copy()
    log = []
    n0 = len(df)

    raw_len = df[C.TEXT_COL].fillna("").str.len()
    overview = pd.DataFrame({
        "statistic": ["rows", "missing text", "missing label", "safe emails", "phishing emails",
                      "exact duplicate texts (raw)", "median length (chars)", "max length (chars)"],
        "value": [n0, int(df[C.TEXT_COL].isna().sum()), int(df[C.LABEL_COL].isna().sum()),
                  int((df[C.LABEL_COL] == "Safe Email").sum()),
                  int((df[C.LABEL_COL] == "Phishing Email").sum()),
                  int(df[C.TEXT_COL].duplicated().sum()),
                  int(raw_len.median()), int(raw_len.max())],
    })
    overview.to_csv(C.TABLES / "data_overview.csv", index=False)

    def step(name, new_df):
        log.append({"step": name, "removed": len(df_ref[0]) - len(new_df), "remaining": len(new_df)})
        df_ref[0] = new_df

    df_ref = [df]
    step("missing text / label", df.dropna(subset=[C.TEXT_COL, C.LABEL_COL]))
    d = df_ref[0]
    step(f"malformed / extreme length (> {C.MAX_CHARS:,} chars)", d[d[C.TEXT_COL].str.len() <= C.MAX_CHARS])

    d = df_ref[0].copy()
    d["text"] = d[C.TEXT_COL].map(clean_text)
    d["label"] = d[C.LABEL_COL].map(C.LABEL_MAP)
    df_ref[0] = d
    step(f"empty / near-empty text (< {C.MIN_CHARS} chars)", d[d["text"].str.len() >= C.MIN_CHARS])
    # the dataset uses the literal word "empty" as a placeholder for a missing body;
    # those rows carry both labels (335 phishing / 198 safe) and contain no signal
    d = df_ref[0]
    step('placeholder text "empty" (no email body)', d[d["text"] != "empty"])

    # exact duplicates (after normalisation) -- conflicting labels removed entirely
    d = df_ref[0]
    n_labels = d.groupby("text")["label"].transform("nunique")
    step("exact duplicates with conflicting labels (all copies)", d[n_labels == 1])
    d = df_ref[0]
    step("exact duplicates (keep first copy)", d.drop_duplicates(subset="text", keep="first"))

    # near duplicates
    d = df_ref[0].reset_index(drop=True)
    groups, n_pairs = near_duplicate_groups(d["text"].tolist(), C.NEAR_DUP_THRESHOLD)
    d["dup_group"] = groups
    grp_labels = d.groupby("dup_group")["label"].transform("nunique")
    df_ref[0] = d
    step(f"near-duplicate groups with conflicting labels (cos >= {C.NEAR_DUP_THRESHOLD})", d[grp_labels == 1])
    d = df_ref[0]
    step(f"near duplicates (cos >= {C.NEAR_DUP_THRESHOLD}, keep one per group)",
         d.drop_duplicates(subset="dup_group", keep="first"))

    d = df_ref[0].reset_index(drop=True)[["text", "label"]]
    print(f"near-duplicate pairs found per view: {n_pairs}")
    pd.DataFrame([{"view": k, "pairs_cos_ge_threshold": v} for k, v in n_pairs.items()]) \
        .to_csv(C.TABLES / "near_duplicate_pairs.csv", index=False)
    sizes = pd.Series(groups).value_counts()
    print(f"near-duplicate groups with >1 email: {(sizes > 1).sum()}, largest group: {sizes.max()}")

    # stratified 70 / 15 / 15 split
    idx = np.arange(len(d))
    tr, tmp = train_test_split(idx, test_size=C.VAL_FRAC + C.TEST_FRAC,
                               stratify=d["label"], random_state=C.SEED)
    va, te = train_test_split(tmp, test_size=C.TEST_FRAC / (C.VAL_FRAC + C.TEST_FRAC),
                              stratify=d["label"].iloc[tmp], random_state=C.SEED)
    d["split"] = ""
    d.loc[tr, "split"], d.loc[va, "split"], d.loc[te, "split"] = "train", "val", "test"
    d.to_csv(C.DATA_DIR / "clean_split.csv", index=False)

    log_df = pd.DataFrame(log)
    log_df.to_csv(C.TABLES / "cleaning_log.csv", index=False)
    print(log_df.to_string(index=False))

    dist = (d.groupby(["split", "label"]).size().unstack(fill_value=0)
              .rename(columns={0: "safe", 1: "phishing"}).reindex(["train", "val", "test"]))
    dist["total"] = dist.sum(axis=1)
    dist["phishing_%"] = (100 * dist["phishing"] / dist["total"]).round(2)
    dist.loc["all"] = [dist["safe"].sum(), dist["phishing"].sum(), dist["total"].sum(),
                       round(100 * dist["phishing"].sum() / dist["total"].sum(), 2)]
    dist.to_csv(C.TABLES / "class_distribution.csv")
    print(dist)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    raw_counts = df[C.LABEL_COL].value_counts().reindex(["Safe Email", "Phishing Email"])
    ax[0].bar(["Safe", "Phishing"], raw_counts.values, color=["#4C78A8", "#E45756"])
    ax[0].set_title(f"Raw dataset (n={n0:,})")
    ax[0].set_ylim(0, raw_counts.max() * 1.12)
    for i, v in enumerate(raw_counts.values):
        ax[0].text(i, v, f"{v:,}", ha="center", va="bottom")
    sub = dist.loc[["train", "val", "test"], ["safe", "phishing"]]
    sub.plot.bar(ax=ax[1], color=["#4C78A8", "#E45756"], rot=0)
    ax[1].set_title(f"After cleaning & de-duplication (n={len(d):,})")
    ax[1].legend(["Safe", "Phishing"])
    for a in ax:
        a.set_ylabel("emails")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "class_distribution.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()




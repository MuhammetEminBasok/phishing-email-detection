"""Step 3: TF-IDF features. The vectorizer is fitted on the TRAINING split only."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config as C


def load_splits():
    d = pd.read_csv(C.DATA_DIR / "clean_split.csv", keep_default_na=False)
    return {s: d[d["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}


def build_features(splits):
    vec = TfidfVectorizer(**C.TFIDF_PARAMS)
    X_train = vec.fit_transform(splits["train"]["text"])      # fit: TRAIN ONLY
    X_val = vec.transform(splits["val"]["text"])              # transform only
    X_test = vec.transform(splits["test"]["text"])            # transform only
    vec.stop_words_ = None   # large, not needed for inference -> smaller saved file
    y = {s: splits[s]["label"].to_numpy() for s in splits}
    return vec, {"train": X_train, "val": X_val, "test": X_test}, y

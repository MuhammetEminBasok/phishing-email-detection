"""Model definitions: Logistic Regression baseline and Keras MLPs."""
import math

import numpy as np
import keras
from keras import layers
from sklearn.linear_model import LogisticRegression

from . import config as C


def make_logreg(c_value, seed=C.SEED):
    return LogisticRegression(
        C=c_value, solver="liblinear", max_iter=C.LR_MAX_ITER,
        class_weight="balanced" if C.USE_CLASS_WEIGHTS else None, random_state=seed,
    )


def make_mlp(input_dim, hidden_units, seed, learning_rate=C.LEARNING_RATE):
    """Dense(ReLU) hidden layers + Dropout, sigmoid output for binary classification."""
    keras.utils.set_random_seed(seed)
    inputs = keras.Input(shape=(input_dim,), name="tfidf")
    x = inputs
    for i, units in enumerate(hidden_units):
        x = layers.Dense(units, activation="relu", name=f"dense_{i + 1}_{units}")(x)
        x = layers.Dropout(C.DROPOUT, seed=seed + i)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="phishing_prob")(x)
    model = keras.Model(inputs, outputs, name="mlp_" + "_".join(map(str, hidden_units)))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    return model


class SparseBatches(keras.utils.PyDataset):
    """Feeds a scipy sparse TF-IDF matrix to Keras, densifying one batch at a time
    (the full dense matrix would need ~1 GB of RAM)."""

    def __init__(self, X, y=None, batch_size=C.BATCH_SIZE, shuffle=False, seed=0, sample_weight=None):
        super().__init__()
        self.X, self.y, self.bs, self.shuffle = X, y, batch_size, shuffle
        self.sw = sample_weight
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(X.shape[0])
        if shuffle:
            self.rng.shuffle(self.order)

    def __len__(self):
        return math.ceil(self.X.shape[0] / self.bs)

    def __getitem__(self, i):
        idx = self.order[i * self.bs:(i + 1) * self.bs]
        xb = self.X[idx].toarray()
        if self.y is None:
            return (xb,)
        yb = self.y[idx].astype("float32")
        if self.sw is not None:
            return xb, yb, self.sw[idx].astype("float32")
        return xb, yb

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)


def predict_proba_mlp(model, X):
    return model.predict(SparseBatches(X, batch_size=1024), verbose=0).ravel()


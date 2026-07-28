import json
import os
import time

import numpy as np
import torch
from torch import nn

from .collector import COUNT_FEATURES, FEATURES, GAP_SECONDS, connect

LOG_IDX = np.array([i for i, f in enumerate(FEATURES) if f in COUNT_FEATURES])

# Floor on the standard deviation used for z-scoring.
#
# Several counters barely move on a stable host: over the 24h baseline n_listen_ports stayed
# at 40-41, giving it a sigma of 0.011 after log1p. A perfectly ordinary drift - one service
# opening five ports overnight - then reads as 11.6 sigma, and that single feature produced
# 66% of the reconstruction error across an entire night. In log1p units 0.1 means "a 10%
# change is roughly one sigma", which keeps real spikes loud (a port scan still lands above
# 20 sigma) while ordinary drift stays quiet.
MIN_STD = 0.1


class AE(nn.Module):
    def __init__(self, n_features, hidden=32, latent=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent),
            nn.ReLU(),
            nn.Linear(latent, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_features),
        )

    def forward(self, x):
        return self.net(x)


def load_samples(db_path, hours=None, exclude=None):
    """Read samples in time order, dropping the first window after a collection gap.

    `hours` keeps only the first N hours of collection - the training period. Without it a
    model retrained later would learn from the very windows it is being evaluated on.

    `exclude` drops windows inside known-incident intervals [(t_start, t_end), ...]. Training
    is unsupervised, so anything left in the data becomes "normal": with the test scenarios
    included, detection of those same scenarios dropped from 4/4 to 2/4.
    """
    db = connect(db_path)
    rows = db.execute("SELECT ts, data FROM samples ORDER BY ts").fetchall()
    db.close()
    if hours and rows:
        cutoff = rows[0][0] + hours * 3600
        rows = [r for r in rows if r[0] <= cutoff]
    if exclude:
        rows = [r for r in rows if not any(a <= r[0] <= b for a, b in exclude)]
    stamps, vectors = [], []
    prev = None
    for ts, blob in rows:
        row = json.loads(blob)
        if not all(f in row for f in FEATURES):
            continue
        if prev is not None and ts - prev > GAP_SECONDS:
            prev = ts
            continue
        prev = ts
        stamps.append(ts)
        vectors.append([row[f] for f in FEATURES])
    return np.array(stamps, dtype=np.int64), np.array(vectors, dtype=np.float32)


def compress(X):
    X = np.asarray(X, dtype=np.float32).copy()
    if X.ndim == 1:
        X = X.reshape(1, -1)
    X[:, LOG_IDX] = np.log1p(X[:, LOG_IDX])
    return X


def normalize(X, mean, std):
    return (compress(X) - mean) / std


def _errors(model, Xn):
    with torch.no_grad():
        tensor = torch.from_numpy(np.asarray(Xn, dtype=np.float32))
        per_feature = (model(tensor) - tensor) ** 2
    return per_feature.mean(dim=1).numpy(), per_feature.numpy()


def train(db_path, out_path, percentile=99.5, epochs=300, batch_size=64, seed=0, hours=None,
          exclude=None, verbose=True):
    stamps, X = load_samples(db_path, hours=hours, exclude=exclude)
    if len(X) < 100:
        raise SystemExit(f"need at least 100 samples to train, got {len(X)}")

    torch.manual_seed(seed)
    split = int(len(X) * 0.8)
    X_train, X_val = compress(X[:split]), compress(X[split:])

    mean = X_train.mean(axis=0)
    std = np.maximum(X_train.std(axis=0), MIN_STD)
    train_n = (X_train - mean) / std
    val_n = (X_val - mean) / std

    model = AE(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    train_t = torch.from_numpy(train_n)
    val_t = torch.from_numpy(val_n)

    best_val, best_state, patience = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train_t))
        for start in range(0, len(order), batch_size):
            batch = train_t[order[start : start + batch_size]]
            opt.zero_grad()
            loss_fn(model(batch), batch).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(val_t), val_t).item()
        if val_loss < best_val - 1e-6:
            best_val, patience = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 30:
                break
        if verbose and epoch % 25 == 0:
            print(f"epoch {epoch:3d}  val_loss {val_loss:.5f}", flush=True)

    model.load_state_dict(best_state)
    model.eval()

    train_err, _ = _errors(model, train_n)
    val_err, _ = _errors(model, val_n)
    threshold = float(np.percentile(train_err, percentile))

    expected_fp = (100.0 - percentile) / 100.0
    val_fp = float((val_err > threshold).mean())
    if val_fp > 2 * expected_fp:
        threshold = max(threshold, float(np.percentile(val_err, percentile)))
        val_fp = float((val_err > threshold).mean())

    checkpoint = {
        "state_dict": model.state_dict(),
        "mean": mean,
        "std": std,
        "feature_names": FEATURES,
        "threshold": threshold,
        "percentile": percentile,
        "trained_at": int(time.time()),
        "n_train": int(len(X_train)),
        "train_span_hours": float((stamps[-1] - stamps[0]) / 3600.0) if len(stamps) > 1 else 0.0,
        "val_fp_rate": val_fp,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(checkpoint, out_path)
    if verbose:
        print(
            f"trained on {len(X_train)} samples "
            f"({checkpoint['train_span_hours']:.1f}h of data), "
            f"threshold={threshold:.5f}, val FP rate={val_fp:.3%} -> {out_path}"
        )
    return checkpoint


class Detector:
    """Loads a saved checkpoint and scores single feature vectors."""

    def __init__(self, model, mean, std, threshold, feature_names, meta=None):
        self.model = model
        self.mean = mean
        self.std = std
        self.threshold = threshold
        self.feature_names = feature_names
        self.meta = meta or {}

    @classmethod
    def load(cls, path):
        ckpt = torch.load(path, weights_only=False)
        if ckpt["feature_names"] != FEATURES:
            raise SystemExit("checkpoint feature schema does not match collector FEATURES")
        model = AE(len(ckpt["feature_names"]))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        meta = {k: ckpt[k] for k in ("trained_at", "n_train", "percentile", "val_fp_rate") if k in ckpt}
        return cls(model, ckpt["mean"], ckpt["std"], ckpt["threshold"], ckpt["feature_names"], meta)

    def score(self, row):
        vector = row if isinstance(row, np.ndarray) else np.array(
            [row[f] for f in self.feature_names], dtype=np.float32
        )
        normalized = normalize(vector, self.mean, self.std)
        total, per_feature = _errors(self.model, normalized)
        return float(total[0]), per_feature[0], normalized[0]

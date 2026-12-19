"""Shared helpers for the supplementary experiments (reviewer response).

Everything here mirrors analysis.ipynb exactly (same split, same seed, same model code) so that
supplementary numbers are comparable with outputs/results.json.

Validation-only scripts call load_dev() and never see the test set.
Only s4_final_retest.py / s5_svm_full_tuned.py call load_test().
"""
import copy
import json
import os
import platform
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SEED = 42
SEEDS = [42, 43, 44, 45, 46]          # multi-seed experiments use exactly these
ROOT = Path(__file__).resolve().parents[1]
NPZ = ROOT / "data" / "mitbih.npz"    # the compressed copy kept in the repository (built by data/make_npz.py)
DATA_DIR = ROOT / "data" if (ROOT / "data" / "mitbih_train.csv").exists() else ROOT.parent   # the original CSVs, read only when the .npz is missing
OUT_DIR = ROOT / "outputs"
SUPP_DIR = OUT_DIR / "supplement"
FIG_DIR = ROOT / "figures"
SUPP_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["N", "S", "V", "F", "Q"]
FS = 125
SVM_CAP = 3000


# ----------------------------------------------------------------------------- data
def _load_data():
    if NPZ.exists():
        with np.load(NPZ) as z:
            tr, te = z["train"], z["test"]
        # column-major, like the arrays pandas gives for the CSVs, so both sources feed identical arrays downstream
        return (np.asfortranarray(tr[:, :187]), tr[:, 187].astype(int),
                np.asfortranarray(te[:, :187]), te[:, 187].astype(int))
    import pandas as pd
    cache =Path(tempfile.gettempdir()) / "ecg_ml_mitbih_cache_v1.npz"
    if cache.exists():
        z = np.load(cache)
        if z["X_train_full"].shape == (87554, 187) and z["X_test"].shape == (21892, 187):
            return z["X_train_full"], z["y_train_full"], z["X_test"], z["y_test"]
    train_df = pd.read_csv(DATA_DIR / "mitbih_train.csv", header=None)
    test_df = pd.read_csv(DATA_DIR / "mitbih_test.csv", header=None)
    X_train_full = train_df.iloc[:, :187].to_numpy(np.float32)
    y_train_full = train_df[187].astype(int).to_numpy()
    X_test = test_df.iloc[:, :187].to_numpy(np.float32)
    y_test = test_df[187].astype(int).to_numpy()
    try:
        np.savez(cache, X_train_full=X_train_full, y_train_full=y_train_full, X_test=X_test, y_test=y_test)
    except OSError:
        pass
    return X_train_full, y_train_full, X_test, y_test


def load_dev():
    """Training CSV only, split exactly as in analysis.ipynb section 4 (85 / 15, stratified, seed 42)."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    X_full, y_full, _, _ = _load_data()
    X_tr, X_val, y_tr, y_val = train_test_split(X_full, y_full, test_size=0.15, stratify=y_full, random_state=SEED)
    scaler = StandardScaler().fit(X_tr)
    return SimpleNamespace(
        X_full=X_full, y_full=y_full, X_tr=X_tr, X_val=X_val, y_tr=y_tr, y_val=y_val,
        X_tr_s=scaler.transform(X_tr).astype(np.float32), X_val_s=scaler.transform(X_val).astype(np.float32))


def load_test():
    """Full training set + test set, standardised as in analysis.ipynb section 9. TEST SET ACCESS."""
    from sklearn.preprocessing import StandardScaler
    X_full, y_full, X_test, y_test = _load_data()
    scaler = StandardScaler().fit(X_full)
    return SimpleNamespace(
        X_full=X_full, y_full=y_full, X_test=X_test, y_test=y_test,
        Xs_full=scaler.transform(X_full).astype(np.float32), Xs_test=scaler.transform(X_test).astype(np.float32))


def stratified_cap(X, y, cap=SVM_CAP, seed=SEED):
    """Same as the notebook: at most `cap` beats per class (changes the class proportions)."""
    r = np.random.default_rng(seed)
    idx = np.concatenate([r.choice(np.where(y == c)[0], min(cap, int((y == c).sum())), replace=False) for c in np.unique(y)])
    return X[idx], y[idx]


# ----------------------------------------------------------------------------- metrics
def f1_from_cm(cm):
    """Per-class F1 from a confusion matrix (rows = true). 0 when undefined, like zero_division=0."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def evaluate(y_true, y_pred, n_classes=5):
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
    labels = list(range(n_classes))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f.mean()),
        "weighted_f1": float(np.average(f, weights=s)),
        "per_class": {CLASS_NAMES[i]: {"precision": float(p[i]), "recall": float(r[i]),
                                       "f1": float(f[i]), "support": int(s[i])} for i in labels},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def macro_f1(y_true, y_pred):
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, labels=list(range(5)), average="macro", zero_division=0))


# ----------------------------------------------------------------------------- io
def _np(o):
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)


def save_json(obj, name):
    path = SUPP_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=_np)
    print("written:", path)
    return path


def load_json(name):
    with open(SUPP_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def load_results():
    with open(OUT_DIR / "results.json", encoding="utf-8") as f:
        return json.load(f)


def env_meta():
    import sklearn
    meta = {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__,
            "platform": platform.platform(), "cpu_threads": os.cpu_count(), "processor": platform.processor()}
    try:
        import torch
        meta |= {"torch": torch.__version__, "cuda": torch.cuda.is_available(),
                 "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    except ImportError:
        pass
    return meta


class Timer:
    def __enter__(self):
        self.t = time.perf_counter(); return self
    def __exit__(self, *a):
        self.elapsed = time.perf_counter() - self.t


# ----------------------------------------------------------------------------- torch models
def torch_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TorchKNN:
    """Brute-force k-NN on GPU - identical to the notebook implementation."""
    def __init__(self, k=5, n_classes=5, batch=2048):
        self.k, self.n_classes, self.batch = k, n_classes, batch
    def fit(self, X, y):
        import torch
        self.dev = torch_device()
        self.X_ = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=self.dev)
        self.y_ = torch.as_tensor(np.array(y), dtype=torch.long, device=self.dev)
        return self
    def kneighbors(self, X, k=None):
        import torch
        k = k or self.k
        with torch.no_grad():
            Xq = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=self.dev)
            out = []
            for i in range(0, len(Xq), self.batch):
                d = torch.cdist(Xq[i:i + self.batch], self.X_, compute_mode="donot_use_mm_for_euclid_dist")
                out.append(torch.topk(d, k, dim=1, largest=False).indices)
            return torch.cat(out)
    def vote(self, nn_idx, k):
        import torch
        with torch.no_grad():
            labels = self.y_[nn_idx[:, :k]]
            counts = torch.nn.functional.one_hot(labels, self.n_classes).sum(1)
            return counts.argmax(1).cpu().numpy()
    def predict(self, X):
        return self.vote(self.kneighbors(X), self.k)


# architectures used in the CNN supplement: name -> (pooling, channel widths)
CNN_ARCHS = {
    "gap_36k": ("gap", (32, 64, 128)),              # spec architecture
    "gap_wide_65k": ("gap", (43, 86, 173)),         # GAP widened to match Flatten's parameter count
    "flatten_65k": ("flatten", (32, 64, 128)),      # notebook's Flatten variant
    "flatten_narrow_36k": ("flatten", (21, 43, 86)),  # Flatten narrowed to match GAP's parameter count
}


def build_cnn(pool="gap", channels=(32, 64, 128), n_classes=5):
    import torch.nn as nn
    c1, c2, c3 = channels
    layers = [nn.Conv1d(1, c1, 5, padding=2), nn.BatchNorm1d(c1), nn.ReLU(), nn.MaxPool1d(2),
              nn.Conv1d(c1, c2, 5, padding=2), nn.BatchNorm1d(c2), nn.ReLU(), nn.MaxPool1d(2),
              nn.Conv1d(c2, c3, 3, padding=1), nn.BatchNorm1d(c3), nn.ReLU()]
    if pool == "gap":
        layers.append(nn.AdaptiveAvgPool1d(1))
    features = nn.Sequential(*layers)
    n_flat = c3 if pool == "gap" else c3 * (187 // 2 // 2)
    head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(n_flat, n_classes))
    # same module registration order as the notebook's ECGCNN (features, then head) -> same initialisation
    model = nn.Module()
    model.features, model.head = features, head
    model.forward = lambda x: head(features(x))
    return model


def class_weight_vector(y, mode):
    """mode: 'none' | 'sqrt' (square root of balanced) | 'balanced' (w_c = N / (K * N_c))."""
    from sklearn.utils.class_weight import compute_class_weight
    if mode == "none":
        return None
    w = compute_class_weight("balanced", classes=np.arange(5), y=y)
    return np.sqrt(w) if mode == "sqrt" else w


def to_t(X, dev):
    import torch
    return torch.as_tensor(np.asarray(X), dtype=torch.float32, device=dev).unsqueeze(1)


def cnn_logits(model, Xt, batch=8192):
    import torch
    model.eval()
    with torch.no_grad():
        return torch.cat([model.forward(Xt[i:i + batch]) for i in range(0, len(Xt), batch)])


def train_cnn(X_train, y_train, X_valid=None, y_valid=None, pool="gap", channels=(32, 64, 128), weight_mode="balanced",
              lr=1e-3, max_epochs=20, patience=4, fixed_epochs=None, batch_size=256, seed=SEED, verbose=False):
    """Same loop as the notebook (Adam, batch 256, early stopping on validation Macro-F1), with lr / weights / width exposed."""
    import torch
    import torch.nn as nn
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    dev = torch_device()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = build_cnn(pool, channels).to(dev)
    wv = class_weight_vector(y_train, weight_mode)
    w = torch.tensor(wv, dtype=torch.float32, device=dev) if wv is not None else None
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt, yt = to_t(X_train, dev), torch.as_tensor(np.array(y_train), dtype=torch.long, device=dev)
    has_val = X_valid is not None
    if has_val:
        Xv, yv = to_t(X_valid, dev), torch.as_tensor(np.array(y_valid), dtype=torch.long, device=dev)
        yv_np = np.asarray(y_valid)
    hist, best_f1, best_state, best_epoch, wait = [], -1.0, None, 0, 0
    for ep in range(1, (fixed_epochs or max_epochs) + 1):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen).to(dev)
        for i in range(0, len(Xt), batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = crit(model.forward(Xt[b]), yt[b])
            loss.backward()
            opt.step()
        rec = {"epoch": ep}
        if has_val:
            logits = cnn_logits(model, Xv)
            pred = logits.argmax(1).cpu().numpy()
            va_f1 = macro_f1(yv_np, pred)
            rec |= {"val_loss": crit(logits, yv).item(), "val_macro_f1": va_f1}
        hist.append(rec)
        if verbose:
            print("  epoch %2d  " % ep + "  ".join(f"{k}={v:.4f}" for k, v in rec.items() if k != "epoch"), flush=True)
        if has_val and fixed_epochs is None:
            if va_f1 > best_f1:
                best_f1, best_epoch, wait = va_f1, ep, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                wait += 1
                if wait >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    n_params = sum(p.numel() for p in model.parameters())
    return model, hist, (best_epoch or len(hist)), n_params

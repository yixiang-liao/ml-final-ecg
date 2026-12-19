"""S2 - separate "more data" from "different class proportions" in the SVM comparison (reviewer point 4).
VALIDATION SET ONLY.  CPU.

Usage:  python s2_svm_decomposition.py --config default      (C = 1, gamma = scale, class_weight = balanced; the notebook's SVM)
        python s2_svm_decomposition.py --config tuned        (the setting chosen in selection.json)

Arms (all trained on the 85 % training part, all scored on the same 13,134 validation beats):
  capped      n = 11,434  class-capped subset (<= 3,000 per class)      -> proportions changed       x 5 subset seeds
  natural     n = 11,434  stratified random subset                      -> original proportions      x 5 subset seeds
  natural_30k n = 30,000  stratified random subset                      -> original proportions      x 1
  full        n = 74,420  whole training part                           -> original proportions      x 1

  capped  vs natural : same size, different proportions   -> effect of rebalancing
  natural vs full    : same proportions, different size   -> effect of data volume
"""
import argparse
import sys
import time

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CLASS_NAMES, SEEDS, env_meta, evaluate, load_dev, load_json, save_json, stratified_cap


def fit_eval(arm, seed, Xa, ya, Xv, yv, params):
    from sklearn.svm import SVC
    t = time.perf_counter()
    m = SVC(kernel="rbf", cache_size=6000 if len(ya) > 40000 else 1000, **params).fit(Xa, ya)
    fit_s = time.perf_counter() - t
    t = time.perf_counter()
    ev = evaluate(yv, m.predict(Xv))
    row = {"arm": arm, "subset_seed": seed, "n_train": int(len(ya)),
           "train_counts": dict(zip(CLASS_NAMES, np.bincount(ya, minlength=5).tolist())),
           "val_macro_f1": ev["macro_f1"], "val_accuracy": ev["accuracy"],
           "val_f1": {c: ev["per_class"][c]["f1"] for c in CLASS_NAMES},
           "val_recall": {c: ev["per_class"][c]["recall"] for c in CLASS_NAMES},
           "val_precision": {c: ev["per_class"][c]["precision"] for c in CLASS_NAMES},
           "n_support_vectors": int(m.n_support_.sum()), "fit_time_s": fit_s, "predict_time_s": time.perf_counter() - t}
    print(f"{arm:12s} seed={seed} n={row['n_train']:6d}  val F1={row['val_macro_f1']:.4f}  fit={fit_s:7.1f}s", flush=True)
    return row


def main():
    from sklearn.model_selection import train_test_split
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=["default", "tuned"], required=True)
    args = ap.parse_args()

    D = load_dev()
    if args.config == "default":
        params = {"C": 1.0, "gamma": "scale", "class_weight": "balanced"}
    else:
        sel = load_json("selection.json")["svm"]["selected"]
        params = {"C": sel["C"], "gamma": sel["gamma"], "class_weight": None if sel["class_weight"] == "none" else "balanced"}
    print("config:", args.config, params, flush=True)

    jobs = []
    n_cap = None
    for s in SEEDS:
        Xc, yc = stratified_cap(D.X_tr_s, D.y_tr, seed=s)
        n_cap = len(yc)
        jobs.append(("capped", s, Xc, yc))
    for s in SEEDS:
        Xn, _, yn, _ = train_test_split(D.X_tr_s, D.y_tr, train_size=n_cap, stratify=D.y_tr, random_state=s)
        jobs.append(("natural", s, Xn, yn))
    Xn, _, yn, _ = train_test_split(D.X_tr_s, D.y_tr, train_size=30000, stratify=D.y_tr, random_state=SEEDS[0])
    jobs.append(("natural_30k", SEEDS[0], Xn, yn))
    jobs.append(("full", SEEDS[0], D.X_tr_s, D.y_tr))

    rows = Parallel(n_jobs=len(jobs))(delayed(fit_eval)(a, s, X, y, D.X_val_s, D.y_val, params) for a, s, X, y in jobs)

    summary = {}
    for arm in ("capped", "natural", "natural_30k", "full"):
        rr = [r for r in rows if r["arm"] == arm]
        v = np.array([r["val_macro_f1"] for r in rr])
        summary[arm] = {"n_runs": len(rr), "n_train": rr[0]["n_train"], "train_counts": rr[0]["train_counts"],
                        "val_macro_f1_mean": float(v.mean()), "val_macro_f1_sd": float(v.std(ddof=1)) if len(v) > 1 else None,
                        "val_macro_f1_min": float(v.min()), "val_macro_f1_max": float(v.max()),
                        "val_f1_mean": {c: float(np.mean([r["val_f1"][c] for r in rr])) for c in CLASS_NAMES},
                        "val_recall_mean": {c: float(np.mean([r["val_recall"][c] for r in rr])) for c in CLASS_NAMES},
                        "val_precision_mean": {c: float(np.mean([r["val_precision"][c] for r in rr])) for c in CLASS_NAMES},
                        "fit_time_s_mean": float(np.mean([r["fit_time_s"] for r in rr]))}
    effects = {
        "proportion_effect_capped_minus_natural": summary["capped"]["val_macro_f1_mean"] - summary["natural"]["val_macro_f1_mean"],
        "size_effect_full_minus_natural": summary["full"]["val_macro_f1_mean"] - summary["natural"]["val_macro_f1_mean"],
        "naive_full_minus_capped": summary["full"]["val_macro_f1_mean"] - summary["capped"]["val_macro_f1_mean"],
    }
    out = {"config": args.config, "params": {k: (v if v is not None else "none") for k, v in params.items()},
           "subset_seeds": SEEDS, "n_val": int(len(D.y_val)), "env": env_meta(), "runs": rows, "summary": summary, "effects": effects}
    print(effects)
    save_json(out, f"svm_decomposition_{args.config}.json")


if __name__ == "__main__":
    main()

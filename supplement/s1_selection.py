"""S1 - make every model choice on validation data (reviewer point 3) + memorisation probes (point 1).
VALIDATION SET ONLY.  CPU.

  LR   : C x class_weight                      (notebook: C = 1, class_weight = balanced, neither compared for the final model)
  DT   : max_depth x class_weight              (notebook: class_weight = balanced never compared)
  SVM  : C x gamma x class_weight on the capped subset (notebook: defaults, no tuning)
  RF   : min_samples_leaf probe + 5 training seeds of the chosen configuration (variability, not selection)

Selection rule (fixed in advance): highest validation Macro-F1; ties broken towards the simpler / default setting.
"""
import sys
import time

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CLASS_NAMES, SEED, SEEDS, env_meta, evaluate, load_dev, load_results, save_json, stratified_cap

N_JOBS = 12


def _cw(name):
    return None if name == "none" else "balanced"


def run_lr(D, C, cw):
    from sklearn.linear_model import LogisticRegression
    t = time.perf_counter()
    m = LogisticRegression(C=C, max_iter=3000, class_weight=_cw(cw), random_state=SEED).fit(D.X_tr_s, D.y_tr)
    ev = evaluate(D.y_val, m.predict(D.X_val_s))
    return {"C": C, "class_weight": cw, "val_macro_f1": ev["macro_f1"], "val_accuracy": ev["accuracy"],
            "val_f1": {c: ev["per_class"][c]["f1"] for c in CLASS_NAMES},
            "n_iter": int(m.n_iter_.max()), "converged": bool(m.n_iter_.max() < 3000), "time_s": time.perf_counter() - t}


def run_dt(D, depth, cw):
    from sklearn.tree import DecisionTreeClassifier
    from common import macro_f1
    t = time.perf_counter()
    m = DecisionTreeClassifier(max_depth=depth, class_weight=_cw(cw), random_state=SEED).fit(D.X_tr, D.y_tr)
    ev = evaluate(D.y_val, m.predict(D.X_val))
    return {"max_depth": "None" if depth is None else depth, "class_weight": cw, "val_macro_f1": ev["macro_f1"],
            "val_accuracy": ev["accuracy"], "train_macro_f1": macro_f1(D.y_tr, m.predict(D.X_tr)),
            "val_f1": {c: ev["per_class"][c]["f1"] for c in CLASS_NAMES},
            "actual_depth": int(m.get_depth()), "n_leaves": int(m.get_n_leaves()), "time_s": time.perf_counter() - t}


def run_svm(Xs, ys, Xv, yv, C, gamma, gamma_mult, cw):
    from sklearn.svm import SVC
    t = time.perf_counter()
    m = SVC(kernel="rbf", C=C, gamma=gamma, class_weight=_cw(cw), cache_size=1000).fit(Xs, ys)
    fit_s = time.perf_counter() - t
    ev = evaluate(yv, m.predict(Xv))
    return {"C": C, "gamma": gamma, "gamma_x_scale": gamma_mult, "class_weight": cw, "val_macro_f1": ev["macro_f1"],
            "val_accuracy": ev["accuracy"], "val_f1": {c: ev["per_class"][c]["f1"] for c in CLASS_NAMES},
            "n_support_vectors": int(m.n_support_.sum()), "fit_time_s": fit_s, "time_s": time.perf_counter() - t}


def run_rf(D, seed, min_samples_leaf=1, cw="balanced", n_jobs=4):
    from sklearn.ensemble import RandomForestClassifier
    m = RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_leaf=min_samples_leaf, class_weight=_cw(cw),
                               n_jobs=n_jobs, random_state=seed).fit(D.X_tr, D.y_tr)
    ev = evaluate(D.y_val, m.predict(D.X_val))
    return {"seed": seed, "min_samples_leaf": min_samples_leaf, "class_weight": cw, "val_macro_f1": ev["macro_f1"],
            "val_accuracy": ev["accuracy"], "val_f1": {c: ev["per_class"][c]["f1"] for c in CLASS_NAMES}}


def pick(rows, default_key):
    """Highest validation Macro-F1; exact ties go to the row flagged as default."""
    best = max(r["val_macro_f1"] for r in rows)
    cands = [r for r in rows if r["val_macro_f1"] == best]
    for r in cands:
        if default_key(r):
            return r
    return cands[0]


def main():
    only_lr = "--only-lr" in sys.argv        # re-run just the LR grid and merge it into the existing selection.json
    D = load_dev()
    R = load_results()
    out = {"env": env_meta(), "seed": SEED, "n_tr": int(len(D.y_tr)), "n_val": int(len(D.y_val)),
           "rule": "highest validation Macro-F1; ties -> default setting"}
    if only_lr:
        from common import load_json
        out = load_json("selection.json")

    # ---------------- logistic regression
    # First pass used C <= 10 and the best value sat on the edge of the grid, so 100 and 1000 were added (validation only).
    LR_C = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    lr_rows = Parallel(n_jobs=N_JOBS)(delayed(run_lr)(D, C, cw) for C in LR_C for cw in ("none", "balanced"))
    lr_best = pick(lr_rows, lambda r: r["C"] == 1.0)
    out["lr"] = {"grid": lr_rows, "C_list": LR_C, "grid_extended_once": "C = 100 and 1000 added after the first pass peaked at the edge (C = 10)",
                 "selected_on_grid_edge": lr_best["C"] in (LR_C[0], LR_C[-1]),
                 "selected": {"C": lr_best["C"], "class_weight": lr_best["class_weight"]},
                 "selected_val_macro_f1": lr_best["val_macro_f1"],
                 "notebook_config": {"C": 1.0, "class_weight": "balanced"},
                 "notebook_config_val_macro_f1": next(r["val_macro_f1"] for r in lr_rows if r["C"] == 1.0 and r["class_weight"] == "balanced")}
    for r in lr_rows:
        print(f"LR  C={r['C']:<5} cw={r['class_weight']:8s} val F1={r['val_macro_f1']:.4f} iter={r['n_iter']}")
    print("LR selected:", out["lr"]["selected"], "\n", flush=True)
    if only_lr:
        save_json(out, "selection.json")
        return

    # ---------------- decision tree
    DT_DEPTHS = [2, 4, 6, 8, 10, 12, 15, 20, 25, 30, None]
    dt_rows = Parallel(n_jobs=N_JOBS)(delayed(run_dt)(D, d, cw) for d in DT_DEPTHS for cw in ("balanced", "none"))
    dt_best = pick(dt_rows, lambda r: r["class_weight"] == "balanced")
    out["dt"] = {"grid": dt_rows, "selected": {"max_depth": dt_best["max_depth"], "class_weight": dt_best["class_weight"]},
                 "selected_val_macro_f1": dt_best["val_macro_f1"],
                 "notebook_config": {"max_depth": "None", "class_weight": "balanced"},
                 "notebook_config_val_macro_f1": next(r["val_macro_f1"] for r in dt_rows if r["max_depth"] == "None" and r["class_weight"] == "balanced"),
                 "best_by_weight": {cw: max((r for r in dt_rows if r["class_weight"] == cw), key=lambda r: r["val_macro_f1"]) for cw in ("balanced", "none")}}
    for r in dt_rows:
        print(f"DT  depth={str(r['max_depth']):5s} cw={r['class_weight']:8s} val F1={r['val_macro_f1']:.4f} train F1={r['train_macro_f1']:.4f}")
    print("DT selected:", out["dt"]["selected"], "\n", flush=True)

    # ---------------- SVM grid on the capped subset
    X_sub, y_sub = stratified_cap(D.X_tr_s, D.y_tr)
    gamma_scale = float(1.0 / (X_sub.shape[1] * X_sub.var()))
    SVM_C = [1.0, 10.0, 100.0, 1000.0]
    SVM_GM = [0.25, 1.0, 4.0]
    svm_rows = Parallel(n_jobs=N_JOBS)(delayed(run_svm)(X_sub, y_sub, D.X_val_s, D.y_val, C, gm * gamma_scale, gm, cw)
                                       for C in SVM_C for gm in SVM_GM for cw in ("balanced", "none"))
    svm_best = pick(svm_rows, lambda r: r["C"] == 1.0 and r["gamma_x_scale"] == 1.0 and r["class_weight"] == "balanced")
    on_edge = {"C": svm_best["C"] in (SVM_C[0], SVM_C[-1]), "gamma": svm_best["gamma_x_scale"] in (SVM_GM[0], SVM_GM[-1])}
    out["svm"] = {"grid": svm_rows, "C_list": SVM_C, "gamma_multipliers": SVM_GM, "gamma_scale": gamma_scale,
                  "n_subset": int(len(y_sub)), "subset_counts": dict(zip(CLASS_NAMES, np.bincount(y_sub, minlength=5).tolist())),
                  "selected": {"C": svm_best["C"], "gamma": svm_best["gamma"], "gamma_x_scale": svm_best["gamma_x_scale"],
                               "class_weight": svm_best["class_weight"]},
                  "selected_val_macro_f1": svm_best["val_macro_f1"], "selected_on_grid_edge": on_edge,
                  "notebook_config": {"C": 1.0, "gamma": "scale", "class_weight": "balanced"},
                  "notebook_config_val_macro_f1": R["validation"]["SVM-RBF (Subset)"]["macro_f1"],
                  "grid_default_cell_val_macro_f1": next(r["val_macro_f1"] for r in svm_rows if r["C"] == 1.0 and r["gamma_x_scale"] == 1.0 and r["class_weight"] == "balanced")}
    for r in svm_rows:
        print(f"SVM C={r['C']:<6} gamma={r['gamma_x_scale']:<4}x cw={r['class_weight']:8s} val F1={r['val_macro_f1']:.4f} nSV={r['n_support_vectors']} fit={r['fit_time_s']:.0f}s")
    print("SVM selected:", out["svm"]["selected"], "edge:", on_edge, "\n", flush=True)
    save_json(out, "selection.json")          # save early: the long SVM jobs depend on it

    # ---------------- random forest: memorisation probe + seed variability
    leaf_rows = [run_rf(D, SEED, leaf, n_jobs=16) for leaf in (1, 2, 5, 10, 20)]
    seed_rows = [run_rf(D, s, 1, n_jobs=16) for s in SEEDS]
    v = np.array([r["val_macro_f1"] for r in seed_rows])
    out["rf"] = {"min_samples_leaf_probe": leaf_rows,
                 "seeds": {"seeds": SEEDS, "runs": seed_rows, "mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                           "min": float(v.min()), "max": float(v.max())},
                 "notebook_val_macro_f1": R["tuning"]["rf"]["best_val_macro_f1"]}
    for r in leaf_rows:
        print(f"RF  min_samples_leaf={r['min_samples_leaf']:<3} val F1={r['val_macro_f1']:.4f}")
    print("RF seeds:", [round(x, 4) for x in v], "mean %.4f sd %.4f" % (v.mean(), v.std(ddof=1)))
    save_json(out, "selection.json")


if __name__ == "__main__":
    main()

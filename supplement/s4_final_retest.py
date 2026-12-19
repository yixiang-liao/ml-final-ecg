"""S4 - final models on the TEST SET (second use of the test set - disclosed in the report).

Two groups:
  unchanged : Nearest Centroid, KNN, Random Forest, both CNNs. Same configuration as analysis.ipynb; refit only to obtain
              per-beat predictions for the paired bootstrap. Their confusion matrices are checked against results.json.
  revised   : Logistic Regression, Decision Tree, SVM-RBF (Subset). Configuration replaced by the one chosen on
              validation in selection.json. A model whose chosen configuration equals the notebook's is treated as unchanged.

Run this when the machine is otherwise idle: the recorded times are compared with the notebook's.
"""
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import (CNN_ARCHS, SEED, SUPP_DIR, TorchKNN, cnn_logits, env_meta, evaluate, load_json, load_results, load_test,
                    save_json, stratified_cap, to_t, torch_device, train_cnn)


def main():
    import torch
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import NearestCentroid
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    D = load_test()
    R = load_results()
    SEL = load_json("selection.json")
    dev = torch_device()
    gpu = f"GPU ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else "CPU"
    N = len(D.y_full)
    out, preds = {}, {"y_test": D.y_test}

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    def run(name, fit_fn, predict_fn, device, n_train, params, changed, why=""):
        sync(); t = time.perf_counter(); model = fit_fn(); sync(); fit_s = time.perf_counter() - t
        t = time.perf_counter(); pred = np.asarray(predict_fn(model)); sync(); pred_s = time.perf_counter() - t
        ev = evaluate(D.y_test, pred)
        old = R["final"][name]
        same_cm = ev["confusion_matrix"] == old["confusion_matrix"]
        out[name] = ev | {"train_time_s": fit_s, "predict_time_s": pred_s, "device": device, "n_train": int(n_train), "params": params,
                          "config_changed": changed, "change_reason": why,
                          "reproduces_notebook_confusion_matrix": bool(same_cm),
                          "notebook": {k: old[k] for k in ("accuracy", "macro_f1", "weighted_f1", "params", "train_time_s", "predict_time_s")}}
        preds[name] = pred
        tag = "REVISED " if changed else ("same CM " if same_cm else "DIFFERS ")
        print(f"{tag} {name:30s} macro-F1={ev['macro_f1']:.4f} (notebook {old['macro_f1']:.4f})  acc={ev['accuracy']:.4f}  "
              f"train={fit_s:7.2f}s predict={pred_s:6.2f}s", flush=True)
        return model

    # ---------------- unchanged configurations
    run("Nearest Centroid", lambda: NearestCentroid().fit(D.Xs_full, D.y_full), lambda m: m.predict(D.Xs_test), "CPU", N,
        "default, standardized", False)
    k = R["tuning"]["knn"]["best_k"]
    run(f"KNN (k={k})", lambda: TorchKNN(k).fit(D.Xs_full, D.y_full), lambda m: m.predict(D.Xs_test), gpu, N, f"k={k}, standardized", False)
    rf = R["tuning"]["rf"]["best"]
    rf_depth = None if rf["max_depth"] == "None" else int(rf["max_depth"])
    run("Random Forest", lambda: RandomForestClassifier(n_estimators=rf["n_estimators"], max_depth=rf_depth, class_weight="balanced",
                                                        n_jobs=-1, random_state=SEED).fit(D.X_full, D.y_full),
        lambda m: m.predict(D.X_test), R["final"]["Random Forest"]["device"], N, R["final"]["Random Forest"]["params"], False)
    Xt = to_t(D.X_test, dev)
    for tag, name in R["cnn"]["names"].items():
        r = R["cnn"]["runs"][tag]
        arch = "gap_36k" if r["pool"] == "gap" else "flatten_65k"
        pool, channels = CNN_ARCHS[arch]
        run(name, lambda: train_cnn(D.X_full, D.y_full, pool=pool, channels=channels, weight_mode="balanced" if r["weighted"] else "none",
                                    fixed_epochs=r["best_epoch"], seed=SEED)[0],
            lambda m: cnn_logits(m, Xt).argmax(1).cpu().numpy(), gpu, N, R["final"][name]["params"], False)

    # ---------------- configurations now chosen on validation
    lr = SEL["lr"]["selected"]
    lr_changed = lr != SEL["lr"]["notebook_config"]
    run("Logistic Regression",
        lambda: LogisticRegression(C=lr["C"], max_iter=3000, class_weight=None if lr["class_weight"] == "none" else "balanced",
                                   random_state=SEED).fit(D.Xs_full, D.y_full),
        lambda m: m.predict(D.Xs_test), "CPU", N, f"multinomial, C={lr['C']:g}, class_weight={lr['class_weight']}", lr_changed,
        "validation prefers this C / class_weight over the notebook's C=1, balanced")

    dt = SEL["dt"]["selected"]
    dt_changed = dt != SEL["dt"]["notebook_config"]
    dt_depth = None if dt["max_depth"] == "None" else int(dt["max_depth"])
    run("Decision Tree",
        lambda: DecisionTreeClassifier(max_depth=dt_depth, class_weight=None if dt["class_weight"] == "none" else "balanced",
                                       random_state=SEED).fit(D.X_full, D.y_full),
        lambda m: m.predict(D.X_test), "CPU", N, f"max_depth={dt['max_depth']}, class_weight={dt['class_weight']}", dt_changed,
        "class_weight now compared on validation")

    sv = SEL["svm"]["selected"]
    X_sub, y_sub = stratified_cap(D.Xs_full, D.y_full)
    svm_sub = run("SVM-RBF (Subset)",
        lambda: SVC(kernel="rbf", C=sv["C"], gamma=sv["gamma"], class_weight=None if sv["class_weight"] == "none" else "balanced",
                    cache_size=4000).fit(X_sub, y_sub),
        lambda m: m.predict(D.Xs_test), "CPU", len(y_sub),
        f"C={sv['C']:g}, gamma={sv['gamma']:.5f} ({sv['gamma_x_scale']:g}x scale), class_weight={sv['class_weight']}, cap 3000/class", True,
        "C, gamma and class_weight tuned on validation (notebook used defaults)")

    out["SVM-RBF (Subset)"]["n_support_vectors"] = int(svm_sub.n_support_.sum())
    out["SVM-RBF (Subset)"]["train_counts"] = {c: int((y_sub == i).sum()) for i, c in enumerate(["N", "S", "V", "F", "Q"])}

    np.savez_compressed(SUPP_DIR / "test_predictions.npz", **{k.replace(" ", "_"): v for k, v in preds.items()})
    save_json({"env": env_meta(), "seed": SEED, "timing_idle": "--idle" in sys.argv, "models": out, "prediction_keys": {k: k.replace(" ", "_") for k in preds if k != "y_test"}},
              "final_retest.json")


if __name__ == "__main__":
    main()

"""S5 - SVM-RBF on all 87,554 training beats with the C / gamma / class_weight chosen on validation (selection.json).
TEST SET (second use, disclosed).  CPU, single thread, slow.
Pass --idle when nothing else is running, so that the recorded times are usable for the cost comparison.

The hyperparameters were tuned on the 11,434-beat capped subset and are transferred unchanged to the full set;
they were not re-tuned at full size (that would cost several hours).
"""
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import SUPP_DIR, env_meta, evaluate, load_json, load_results, load_test, save_json


def main():
    from sklearn.svm import SVC
    D = load_test()
    R = load_results()
    sv = load_json("selection.json")["svm"]["selected"]
    params = {"C": sv["C"], "gamma": sv["gamma"], "class_weight": None if sv["class_weight"] == "none" else "balanced"}
    print("fitting SVC on", D.Xs_full.shape, params, flush=True)
    t = time.perf_counter()
    m = SVC(kernel="rbf", cache_size=8000, **params).fit(D.Xs_full, D.y_full)
    fit_s = time.perf_counter() - t
    print(f"fit {fit_s:.0f}s, nSV={int(m.n_support_.sum())}", flush=True)
    t = time.perf_counter()
    pred = m.predict(D.Xs_test)
    pred_s = time.perf_counter() - t
    ev = evaluate(D.y_test, pred)
    old = R["final"]["SVM-RBF (Full)"]
    out = ev | {"train_time_s": fit_s, "predict_time_s": pred_s, "device": "CPU", "n_train": int(len(D.y_full)),
                "params": f"C={sv['C']:g}, gamma={sv['gamma']:.5f} ({sv['gamma_x_scale']:g}x scale), class_weight={sv['class_weight']}, all training beats",
                "n_support_vectors": int(m.n_support_.sum()), "config_changed": True,
                "change_reason": "C, gamma and class_weight tuned on validation with the capped subset, transferred to the full set",
                "timing_note": ("measured on an otherwise idle machine" if "--idle" in sys.argv else
                                "measured while other supplementary jobs were running; not comparable with the notebook's timing"),
                "timing_idle": "--idle" in sys.argv,
                "notebook": {k: old[k] for k in ("accuracy", "macro_f1", "weighted_f1", "params", "train_time_s", "predict_time_s", "n_support_vectors")}}
    print(f"SVM-RBF (Full) tuned: macro-F1={ev['macro_f1']:.4f} (notebook {old['macro_f1']:.4f}) acc={ev['accuracy']:.4f}")
    np.savez_compressed(SUPP_DIR / "test_predictions_svm_full.npz", pred=pred, y_test=D.y_test)
    save_json({"env": env_meta(), "model": out}, "svm_full_tuned.json")


if __name__ == "__main__":
    main()

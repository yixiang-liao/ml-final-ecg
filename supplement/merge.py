"""Merge the supplementary result files into outputs/results_supplement.json.

Report and slides read every supplementary number from that single file (plus outputs/results.json for the original run).
"""
import datetime
import itertools
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CLASS_NAMES, CNN_ARCHS, OUT_DIR, SEED, SEEDS, SUPP_DIR, _np, env_meta, load_json, load_results

import json


def msd(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None, "min": float(v.min()), "max": float(v.max()),
            "n": int(len(v)), "values": v.tolist()}


def welch(a, b):
    """Difference of means a - b with a Welch 95 % interval (n = number of seeds per arm)."""
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = stats.ttest_ind(a, b, equal_var=False)
    lo, hi = r.confidence_interval(0.95)
    return {"diff": float(a.mean() - b.mean()), "ci95": [float(lo), float(hi)], "p": float(r.pvalue), "df": float(r.df),
            "ci_excludes_zero": bool(lo > 0 or hi < 0), "n_a": int(len(a)), "n_b": int(len(b))}


def prec(f1, rec):
    return f1 * rec / (2 * rec - f1) if (2 * rec - f1) > 0 else 0.0


def cnn_block():
    runs = []
    seeds_done = []
    for s in SEEDS:
        try:
            runs += load_json(f"cnn_seed{s}.json")["runs"]
            seeds_done.append(s)
        except FileNotFoundError:
            print("  missing CNN seed", s)
    key = lambda r: (r["protocol"], r["arch"], r["weight_mode"], r["lr"])
    cells = {}
    for k, grp in itertools.groupby(sorted(runs, key=key), key=key):
        g = sorted(grp, key=lambda r: r["seed"])
        f = [r["val_macro_f1"] for r in g]
        cells[k] = {"protocol": k[0], "arch": k[1], "pool": g[0]["pool"], "n_params": g[0]["n_params"], "weight_mode": k[2], "lr": k[3],
                    "max_epochs": g[0]["max_epochs"], "patience": g[0]["patience"], "seeds": [r["seed"] for r in g],
                    "val_macro_f1": msd(f),
                    "best_epoch_mean": float(np.mean([r["best_epoch"] for r in g])), "epochs_run_mean": float(np.mean([r["epochs_run"] for r in g])),
                    "hit_max_epochs_share": float(np.mean([r["hit_max_epochs"] for r in g])),
                    "mean_abs_step": msd([r["mean_abs_step"] for r in g]),
                    "val_f1": {c: float(np.mean([r["val_f1"][c] for r in g])) for c in CLASS_NAMES},
                    "val_recall": {c: float(np.mean([r["val_recall"][c] for r in g])) for c in CLASS_NAMES},
                    # precision is recovered from F1 and recall: P = F1 * R / (2R - F1)
                    "val_precision": {c: float(np.mean([prec(r["val_f1"][c], r["val_recall"][c]) for r in g])) for c in CLASS_NAMES},
                    "val_accuracy": float(np.mean([r["val_accuracy"] for r in g])),
                    "last5_mean": msd([float(np.mean(r["val_curve"][-5:])) for r in g]),
                    "time_s_mean": float(np.mean([r["time_s"] for r in g]))}
    V = lambda p, a, w, lr: cells[(p, a, w, lr)]["val_macro_f1"]["values"]
    LRS = [1e-3, 3e-4]

    def con(name, question, a, b):
        return {"name": name, "question": question, "a": dict(zip(("protocol", "arch", "weight_mode", "lr"), a)),
                "b": dict(zip(("protocol", "arch", "weight_mode", "lr"), b))} | welch(V(*a), V(*b))

    contrasts = []
    for lr in LRS:
        for w in ("none", "sqrt", "balanced"):
            contrasts += [
                con("C1a", "time axis at equal size (65k): Flatten - wide GAP", ("long", "flatten_65k", w, lr), ("long", "gap_wide_65k", w, lr)),
                con("C1b", "time axis at equal size (36k): narrow Flatten - GAP", ("long", "flatten_narrow_36k", w, lr), ("long", "gap_36k", w, lr)),
                con("C1c", "more parameters, pooling unchanged: wide GAP - GAP", ("long", "gap_wide_65k", w, lr), ("long", "gap_36k", w, lr)),
                con("C1d", "more parameters, Flatten: Flatten 65k - narrow Flatten 36k", ("long", "flatten_65k", w, lr), ("long", "flatten_narrow_36k", w, lr)),
            ]
    for a in CNN_ARCHS:
        for w in ("none", "sqrt", "balanced"):
            contrasts.append(con("C2", "smaller learning rate: lr 3e-4 - lr 1e-3", ("long", a, w, 3e-4), ("long", a, w, 1e-3)))
        for lr in LRS:
            contrasts += [con("C3a", "sqrt weights - no weights", ("long", a, "sqrt", lr), ("long", a, "none", lr)),
                          con("C3b", "balanced weights - no weights", ("long", a, "balanced", lr), ("long", a, "none", lr)),
                          con("C3c", "sqrt weights - balanced weights", ("long", a, "sqrt", lr), ("long", a, "balanced", lr))]
    for a in ("gap_36k", "flatten_65k"):
        for w in ("none", "balanced"):
            contrasts.append(con("C0", "longer patience at lr 1e-3: long - orig protocol", ("long", a, w, 1e-3), ("orig", a, w, 1e-3)))

    long_cells = [c for c in cells.values() if c["protocol"] == "long"]
    best = max(long_cells, key=lambda c: c["val_macro_f1"]["mean"])
    return {"seeds": seeds_done, "n_runs": len(runs), "archs": {a: {"pool": p, "channels": list(ch)} for a, (p, ch) in CNN_ARCHS.items()},
            "protocols": load_json(f"cnn_seed{seeds_done[0]}.json")["protocols"],
            "cells": list(cells.values()), "contrasts": contrasts,
            "best_long_cell": {k: best[k] for k in ("arch", "weight_mode", "lr", "n_params")} | {"val_macro_f1": best["val_macro_f1"]},
            "outcome_note": "best validation Macro-F1 per run (optimistic for all configurations alike); mean and SD over training seeds",
            "runs": [{k: v for k, v in r.items() if k not in ("val_loss_curve",)} for r in runs]}


def main():
    R = load_results()
    sel = load_json("selection.json")
    imp = load_json("importance_audit.json")
    retest = load_json("final_retest.json")
    boot = load_json("bootstrap.json")
    dec = {c: load_json(f"svm_decomposition_{c}.json") for c in ("default", "tuned")}
    for d in dec.values():
        d.pop("env", None)

    # ---- final model set (revised entries replace the notebook's)
    final = {n: m for n, m in retest["models"].items()}
    try:
        full = load_json("svm_full_tuned.json")["model"]
        final["SVM-RBF (Full)"] = full
        full_tuned = True
    except FileNotFoundError:
        final["SVM-RBF (Full)"] = R["final"]["SVM-RBF (Full)"] | {"config_changed": False, "notebook": {k: R["final"]["SVM-RBF (Full)"][k] for k in ("accuracy", "macro_f1", "params")},
                                                                  "reproduces_notebook_confusion_matrix": None}
        full_tuned = False
    order = R["final_order"]
    assert set(order) == set(final), (order, list(final))
    ranking = sorted(order, key=lambda m: -final[m]["macro_f1"])
    assert ranking == boot["ranking"], (ranking, boot["ranking"])

    changed = [m for m in order if final[m].get("config_changed")]
    refit_same = [m for m in order if not final[m].get("config_changed") and final[m].get("reproduces_notebook_confusion_matrix") is not None]
    disclosure = {
        "retested_with_new_configuration": changed,
        "refit_with_same_configuration": refit_same,
        "all_refits_reproduce_notebook": all(final[m]["reproduces_notebook_confusion_matrix"] for m in refit_same),
        "not_reproducing": [m for m in refit_same if not final[m]["reproduces_notebook_confusion_matrix"]],
        "svm_full_retested": full_tuned,
        "table": [{"model": m, "notebook_params": final[m]["notebook"]["params"], "notebook_macro_f1": final[m]["notebook"]["macro_f1"],
                   "notebook_accuracy": final[m]["notebook"]["accuracy"], "revised_params": final[m]["params"],
                   "revised_macro_f1": final[m]["macro_f1"], "revised_accuracy": final[m]["accuracy"],
                   "delta_macro_f1": final[m]["macro_f1"] - final[m]["notebook"]["macro_f1"], "reason": final[m].get("change_reason", "")} for m in changed],
        "notebook_ranking": R["ranking"], "revised_ranking": ranking,
        "note": "The test set was scored a second time for the models listed in retested_with_new_configuration. The new configurations were "
                "chosen on validation data only, but the decision to revisit these models was made after the first test results were known.",
    }

    sf, ss = final["SVM-RBF (Full)"], final["SVM-RBF (Subset)"]
    svm_cmp = {"full": {k: sf.get(k) for k in ("accuracy", "macro_f1", "train_time_s", "predict_time_s", "n_train", "n_support_vectors", "params")},
               "subset": {k: ss.get(k) for k in ("accuracy", "macro_f1", "train_time_s", "predict_time_s", "n_train", "n_support_vectors", "params", "train_counts")},
               "macro_f1_diff": sf["macro_f1"] - ss["macro_f1"], "time_ratio": sf["train_time_s"] / ss["train_time_s"],
               "full_is_tuned": full_tuned, "timing_note": sf.get("timing_note", "")}

    knn = R["tuning"]["knn"]
    dt_none = R["tuning"]["dt"]["curve"][-1]
    leakage = {
        "audit": imp["leakage_audit"],
        "validation_split": "random stratified 15 % of the training CSV (beats, not patients) - patient overlap between training part and validation is certain by construction",
        "test_split": "the CSV has no patient identifier; train and test class shares differ by at most "
                      f"{imp['leakage_audit']['max_abs_share_difference'] * 100:.3f} percentage points, as a stratified beat-level split would give",
        "memorisation_pattern": {
            "knn_val_macro_f1": dict(zip([str(k) for k in knn["k_list"]], knn["val_macro_f1"])), "knn_best_k": knn["best_k"],
            "dt_best_max_depth": R["tuning"]["dt"]["best_max_depth"], "dt_unlimited_actual_depth": dt_none["actual_depth"],
            "dt_unlimited_train_macro_f1": dt_none["train_macro_f1"], "dt_unlimited_val_macro_f1": dt_none["val_macro_f1"],
            "rf_best_max_depth": R["tuning"]["rf"]["best"]["max_depth"],
            "rf_min_samples_leaf_probe": sel["rf"]["min_samples_leaf_probe"],
            "rf_leaf_monotone_decreasing": bool(all(a["val_macro_f1"] > b["val_macro_f1"] for a, b in zip(sel["rf"]["min_samples_leaf_probe"], sel["rf"]["min_samples_leaf_probe"][1:]))),
            "svm_selected_C": sel["svm"]["selected"]["C"],
        },
    }

    mean_f1 = {c: float(np.mean([final[m]["per_class"][c]["f1"] for m in order])) for c in CLASS_NAMES}
    timing_idle = bool(retest.get("timing_idle")) and (not full_tuned or bool(final["SVM-RBF (Full)"].get("timing_idle")))
    out = {
        "meta": {"created": datetime.datetime.now().isoformat(timespec="seconds"), "seed": SEED, "seeds_multi": SEEDS, "env": env_meta(),
                 "timing_idle": timing_idle,
                 "timing_note": ("final-model times were measured in the supplementary run on an otherwise idle machine" if timing_idle else
                                 "final-model times were measured while other jobs were running and are NOT usable for cost comparisons"),
                 "scripts": ["s1_selection.py", "s2_svm_decomposition.py", "s3_cnn_ablation.py", "s4_final_retest.py", "s5_svm_full_tuned.py",
                             "s6_bootstrap.py", "s7_importance_audit.py", "s8_figures.py", "merge.py"],
                 "source_of_original_numbers": "outputs/results.json (analysis.ipynb, not re-run)"},
        "leakage": leakage,
        # Numbers quoted from the literature (not results of this project). Verified against the sources on 2026-12-15.
        "literature": {
            "de_chazal_2004": {"doi": "10.1109/TBME.2004.827359", "n_recordings_used": 44, "n_recordings_total": 48,
                               "split": "inter-patient, DS1 / DS2 with 22 recordings each",
                               "sveb_sensitivity": 0.759, "sveb_positive_predictivity": 0.385,
                               "note": "different method, features and data handling - not comparable with this project's scores"},
            "mitbih_paced_records": {"records": [102, 104, 107, 217], "source": "PhysioNet MIT-BIH Arrhythmia Database directory"},
            "aami_ec57": {"verified_directly": False, "note": "standard text not consulted; statements follow de Chazal et al. 2004"},
        },
        "selection": {k: sel[k] for k in ("rule", "lr", "dt", "svm", "rf")},
        "final": final, "final_order": order, "ranking": ranking, "best_model": ranking[0],
        "mean_f1_per_class": mean_f1, "hardest_classes": sorted(CLASS_NAMES, key=lambda c: mean_f1[c])[:2],
        "retest_disclosure": disclosure, "svm_comparison": svm_cmp,
        "bootstrap": boot,
        "svm_decomposition": dec,
        "cnn": cnn_block(),
        "importance": imp["importance"],
    }
    path = OUT_DIR / "results_supplement.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=_np)
    print("written:", path, f"({path.stat().st_size / 1e6:.2f} MB)")
    print("ranking:", [(m, round(final[m]["macro_f1"], 4)) for m in ranking])
    print("changed:", changed, "| refits reproduce notebook:", disclosure["all_refits_reproduce_notebook"])


if __name__ == "__main__":
    main()

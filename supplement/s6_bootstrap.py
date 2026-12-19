"""S6 - uncertainty of the test-set comparison (reviewer points 2 and 6). No model is trained here.

  * beat-level non-parametric bootstrap, B = 2,000, seed 42, percentile 95 % intervals, of test Macro-F1, per-class F1,
    accuracy and the 4-class sensitivity scores - for every final model
  * paired differences between models (same resampled beats for both models)
  * how often each model ranks first
  * 4-class sensitivity analysis (Q removed)

The resampling unit is the BEAT. Beats of one patient are correlated and the CSV has no patient identifier, so these
intervals are a LOWER bound on the real uncertainty (a patient-level bootstrap would be wider).

Models without stored per-beat predictions are bootstrapped from their confusion matrix, which gives the same marginal
interval (the statistic depends only on the (true, predicted) pairs) but cannot be paired with other models.
"""
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CLASS_NAMES, SEED, SUPP_DIR, f1_from_cm, load_json, load_results, save_json

B = 2000
NSVF = [0, 1, 2, 3]


def stats_from_cm(cm):
    f = f1_from_cm(cm)
    cm4 = cm.copy(); cm4[4, :] = 0                       # variant b: true-Q beats removed from the test set
    f4b = f1_from_cm(cm4)[NSVF]
    return np.concatenate([[f.mean(), f[NSVF].mean(), f4b.mean(), np.trace(cm) / cm.sum()], f])
STAT_NAMES = ["macro_f1", "macro_f1_4class", "macro_f1_4class_drop_q_beats", "accuracy"] + [f"f1_{c}" for c in CLASS_NAMES]


def ci(v, lo=2.5, hi=97.5):
    return [float(np.percentile(v, lo)), float(np.percentile(v, hi))]


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(mid - half), float(mid + half)]


def main():
    R = load_results()
    retest = load_json("final_retest.json")
    z = np.load(SUPP_DIR / "test_predictions.npz")
    y = z["y_test"]
    n = len(y)

    # final model set: revised numbers replace the notebook's where the configuration changed
    models, codes, source = {}, {}, {}
    for name, m in retest["models"].items():
        models[name] = m
        codes[name] = 5 * y + z[retest["prediction_keys"][name]]
        source[name] = "per-beat predictions"
    try:
        full = load_json("svm_full_tuned.json")["model"]
        zf = np.load(SUPP_DIR / "test_predictions_svm_full.npz")
        assert np.array_equal(zf["y_test"], y)
        models["SVM-RBF (Full)"] = full
        codes["SVM-RBF (Full)"] = 5 * y + zf["pred"]
        source["SVM-RBF (Full)"] = "per-beat predictions"
    except FileNotFoundError:
        cm = np.array(R["final"]["SVM-RBF (Full)"]["confusion_matrix"])
        models["SVM-RBF (Full)"] = R["final"]["SVM-RBF (Full)"] | {"config_changed": False}
        codes["SVM-RBF (Full)"] = np.repeat(np.arange(25), cm.ravel())
        source["SVM-RBF (Full)"] = "confusion matrix (notebook configuration, not paired)"
    names = list(models)

    rng = np.random.default_rng(SEED)
    boot = {m: np.empty((B, len(STAT_NAMES))) for m in names}
    for b in range(B):
        idx = rng.integers(0, n, n)
        for m in names:
            boot[m][b] = stats_from_cm(np.bincount(codes[m][idx], minlength=25).reshape(5, 5))

    point = {m: stats_from_cm(np.bincount(codes[m], minlength=25).reshape(5, 5)) for m in names}
    per_model = {}
    for m in names:
        per_model[m] = {"source": source[m], "config_changed": bool(models[m].get("config_changed", False))}
        for j, s in enumerate(STAT_NAMES):
            lo, hi = ci(boot[m][:, j])
            per_model[m][s] = {"point": float(point[m][j]), "ci95": [lo, hi], "ci_width": hi - lo, "boot_se": float(boot[m][:, j].std(ddof=1))}
        assert abs(per_model[m]["macro_f1"]["point"] - models[m]["macro_f1"]) < 1e-12

    ranking = sorted(names, key=lambda m: -point[m][0])
    paired_ok = [m for m in ranking if source[m].startswith("per-beat")]

    def diff(a, b, stat=0):
        d = boot[a][:, stat] - boot[b][:, stat]
        return {"a": a, "b": b, "point": float(point[a][stat] - point[b][stat]), "ci95": ci(d), "ci98_3_bonferroni3": ci(d, 100 * 0.05 / 6, 100 * (1 - 0.05 / 6)),
                "share_a_better": float((d > 0).mean()), "ci95_excludes_zero": bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0),
                "bonferroni_excludes_zero": bool(np.percentile(d, 100 * 0.05 / 6) > 0 or np.percentile(d, 100 * (1 - 0.05 / 6)) < 0)}

    # The three models the reviewer compared (unchanged configurations) and, separately, every model against the best one.
    trio = [m for m in ranking if m in ("Random Forest", "KNN (k=3)") or m.startswith("1D-CNN (Flatten")]
    assert len(trio) == 3 and all(m in paired_ok for m in trio)
    pairs_trio = [diff(trio[0], trio[1]), diff(trio[0], trio[2]), diff(trio[1], trio[2])]
    pairs_trio_4class = [diff(trio[0], trio[1], 1), diff(trio[0], trio[2], 1), diff(trio[1], trio[2], 1)]
    best = ranking[0]
    vs_best = [diff(best, m) for m in ranking[1:] if best in paired_ok and m in paired_ok]
    top_group = [best] + [p["b"] for p in vs_best if not p["ci95_excludes_zero"]]
    # Simultaneous version: Bonferroni over all comparisons with the top-ranked model (alpha / m per comparison).
    # Claiming "A is better than B" is the error to guard against, so the wider interval is the conservative choice.
    m_cmp = len(vs_best)
    a_lo, a_hi = 100 * 0.05 / (2 * m_cmp), 100 * (1 - 0.05 / (2 * m_cmp))
    def simultaneous(pairs, stat):
        for p in pairs:
            d = boot[p["a"]][:, stat] - boot[p["b"]][:, stat]
            p["ci_simultaneous"] = ci(d, a_lo, a_hi)
            p["simultaneous_excludes_zero"] = bool(p["ci_simultaneous"][0] > 0 or p["ci_simultaneous"][1] < 0)
    simultaneous(vs_best, 0)
    top_group_sim = [best] + [p["b"] for p in vs_best if not p["simultaneous_excludes_zero"]]
    top3 = ranking[:3]
    pairs_adjacent = [diff(ranking[i], ranking[i + 1]) for i in range(len(ranking) - 1) if ranking[i] in paired_ok and ranking[i + 1] in paired_ok]
    named = {}
    if "SVM-RBF (Full)" in paired_ok and "SVM-RBF (Subset)" in paired_ok:
        named["svm_full_minus_subset"] = diff("SVM-RBF (Full)", "SVM-RBF (Subset)")
    cnn_names = [m for m in ranking if m.startswith("1D-CNN")]
    if len(cnn_names) == 2:
        named["cnn_flatten_minus_gap_spec"] = diff(cnn_names[0], cnn_names[1])
    vs_best_4class = [diff(best, m, 1) for m in ranking[1:] if best in paired_ok and m in paired_ok]
    simultaneous(vs_best_4class, 1)
    top_group_sim_4 = [best] + [p["b"] for p in vs_best_4class if not p["simultaneous_excludes_zero"]]
    top_group_4 = [best] + [p["b"] for p in vs_best_4class if not p["ci95_excludes_zero"]]

    # how often is each model ranked first / in the top 3 (marginal for the unpaired model -> only paired ones are used)
    M = np.stack([boot[m][:, 0] for m in paired_ok], 1)
    order = np.argsort(-M, axis=1)
    rank_first = {m: float((order[:, 0] == i).mean()) for i, m in enumerate(paired_ok)}
    M4 = np.stack([boot[m][:, 1] for m in paired_ok], 1)
    rank_first_4 = {m: float((np.argmax(M4, 1) == i).mean()) for i, m in enumerate(paired_ok)}

    # 4-class sensitivity
    ranking4 = sorted(names, key=lambda m: -point[m][1])
    sens = {"definition_a": "mean of the N, S, V, F F1 scores of the 5-class predictions (Q score dropped from the average)",
            "definition_b": "all true-Q test beats removed, then mean F1 of N, S, V, F",
            "ranking_5class": ranking, "ranking_4class": ranking4, "ranking_changed": ranking != ranking4,
            "top3_same_set": set(ranking[:3]) == set(ranking4[:3]),
            "drop": {m: float(point[m][0] - point[m][1]) for m in names}}

    # F class: how little 162 beats can tell us
    cmb = np.bincount(codes[best], minlength=25).reshape(5, 5)
    nF = int(cmb[3].sum()); tpF = int(cmb[3, 3])
    f_class = {"n_test_beats": nF, "share_of_test": nF / n, "best_model": best, "recall": tpF / nF, "recall_wilson95": wilson(tpF, nF),
               "recall_change_per_beat": 1 / nF,
               "f1_ci_width": {m: per_model[m]["f1_F"]["ci_width"] for m in ranking},
               "f1_ci95": {m: per_model[m]["f1_F"]["ci95"] for m in ranking},
               "f1_point": {m: per_model[m]["f1_F"]["point"] for m in ranking}}

    gap_top3 = float(point[top3[0]][0] - point[top3[2]][0])
    gap_trio = float(point[trio[0]][0] - point[trio[2]][0])
    gap_top_group = float(point[top_group[0]][0] - point[top_group[-1]][0])
    out = {"method": {"B": B, "seed": SEED, "unit": "beat", "interval": "percentile 95%", "n_test": int(n),
                      "caveat": "beat-level resampling ignores within-patient correlation; real intervals are wider"},
           "stat_names": STAT_NAMES, "ranking": ranking, "top3": top3, "gap_top1_top3": gap_top3,
           "trio": trio, "gap_trio": gap_trio, "top_group": top_group, "gap_top_group": gap_top_group,
           "top_group_rule": "best model plus every model whose paired 95% interval for (best - model) includes zero",
           "top_group_simultaneous": top_group_sim, "top_group_4class": top_group_4, "top_group_simultaneous_4class": top_group_sim_4,
           "simultaneous_rule": f"as top_group, with Bonferroni-adjusted intervals over the {m_cmp} comparisons with the top-ranked model "
                                f"({100 - 100 * 0.05 / m_cmp:.3f}% per comparison)",
           "n_comparisons_with_best": m_cmp,
           "per_model": per_model, "paired_trio": pairs_trio, "paired_trio_4class": pairs_trio_4class, "vs_best": vs_best,
           "paired_adjacent": pairs_adjacent, "named_pairs": named, "vs_best_4class": vs_best_4class,
           "any_trio_pair_separated_ci95": any(p["ci95_excludes_zero"] for p in pairs_trio),
           "any_trio_pair_separated_bonferroni": any(p["bonferroni_excludes_zero"] for p in pairs_trio),
           "rank_first_share": rank_first, "rank_first_share_4class": rank_first_4,
           "sensitivity_4class": sens, "f_class": f_class,
           "reviewer_claims_checked": {
               "rf_macro_f1_ci": {"reviewer": [0.889, 0.876, 0.901]}, "cnn_macro_f1_ci": {"reviewer": [0.879, 0.863, 0.893]},
               "knn_macro_f1_ci": {"reviewer": [0.877, 0.863, 0.890]}, "f_ci_width": {"reviewer": 0.10}, "rf_4class": {"reviewer": [0.889, 0.868]}}}
    for m in ranking:
        s = per_model[m]
        print(f"{m:30s} F1={s['macro_f1']['point']:.4f} [{s['macro_f1']['ci95'][0]:.4f}, {s['macro_f1']['ci95'][1]:.4f}]  "
              f"4-class={s['macro_f1_4class']['point']:.4f}  F1_F width={s['f1_F']['ci_width']:.3f}  ({source[m]})")
    print("top group (unadjusted 95%):", top_group, "| simultaneous:", top_group_sim, "| 4-class:", top_group_4, "| 4-class simultaneous:", top_group_sim_4)
    for p in vs_best[:4]:
        print("   sim", p["b"], [round(x, 4) for x in p["ci_simultaneous"]])
    for p in pairs_trio + vs_best:
        print(f"  {p['a']} - {p['b']}: {p['point']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]  P(a>b)={p['share_a_better']:.3f}")
    print("rank first:", {k: round(v, 3) for k, v in rank_first.items() if v > 0})
    save_json(out, "bootstrap.json")


if __name__ == "__main__":
    main()

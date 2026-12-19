"""S7 - (a) is "the first 40 samples matter most" robust?  (b) leakage audit.   (reviewer points 6 and 1)

(a) VALIDATION SET ONLY. The notebook reports impurity (Gini) importance, which is biased when neighbouring samples are
    highly correlated. Two checks that do not rely on impurity:
      grouped permutation importance : shuffle one whole time segment across validation beats (all columns of the segment
                                       together, so within-segment correlation is kept) and measure the Macro-F1 drop
      refit                          : retrain the forest with only / without each coarse segment
    Neither is assumption-free: segments are still correlated with each other, and shuffling breaks the zero-padding pattern.

(b) Audit of the files themselves (no model, test labels only used to count label agreement of duplicated rows):
      exact duplicate rows inside train, inside test and across train / test; class proportions of the two files.
    The CSV has no patient identifier, so patient overlap cannot be measured directly.
"""
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CLASS_NAMES, FS, SEED, _load_data, env_meta, load_dev, macro_f1, save_json

N_REPEATS = 10
COARSE = [(0, 40), (40, 100), (100, 187)]
FINE = [(a, min(a + 20, 187)) for a in range(0, 187, 20)]


def rf(X, y, seed=SEED):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=200, max_depth=None, class_weight="balanced", n_jobs=16, random_state=seed).fit(X, y)


def seg_name(a, b):
    return f"{a}-{b - 1}"


def main():
    D = load_dev()
    model = rf(D.X_tr, D.y_tr)
    base = macro_f1(D.y_val, model.predict(D.X_val))
    imp = model.feature_importances_
    rng = np.random.default_rng(SEED)

    def perm_drop(a, b):
        drops = []
        for _ in range(N_REPEATS):
            Xp = D.X_val.copy()
            Xp[:, a:b] = D.X_val[rng.permutation(len(Xp)), a:b]
            drops.append(base - macro_f1(D.y_val, model.predict(Xp)))
        return drops

    def table(segs):
        rows = []
        for a, b in segs:
            d = perm_drop(a, b)
            rows.append({"segment": seg_name(a, b), "start": a, "end_exclusive": b, "n_samples": b - a,
                         "t_start_s": a / FS, "t_end_s": b / FS, "impurity_share": float(imp[a:b].sum()),
                         "perm_drop_mean": float(np.mean(d)), "perm_drop_sd": float(np.std(d, ddof=1)), "perm_drops": d})
            print(f"  segment {rows[-1]['segment']:8s} impurity share={rows[-1]['impurity_share']:.3f}  "
                  f"perm drop={rows[-1]['perm_drop_mean']:.4f} +/- {rows[-1]['perm_drop_sd']:.4f}", flush=True)
        tot = sum(r["perm_drop_mean"] for r in rows)
        for r in rows:
            r["perm_drop_share"] = r["perm_drop_mean"] / tot
        return rows

    print("baseline val Macro-F1 = %.4f" % base)
    coarse, fine = table(COARSE), table(FINE)

    refit = []
    for a, b in COARSE:
        cols_only = np.arange(a, b)
        cols_wo = np.r_[0:a, b:187]
        f_only = macro_f1(D.y_val, rf(D.X_tr[:, cols_only], D.y_tr).predict(D.X_val[:, cols_only]))
        f_wo = macro_f1(D.y_val, rf(D.X_tr[:, cols_wo], D.y_tr).predict(D.X_val[:, cols_wo]))
        refit.append({"segment": seg_name(a, b), "only_this_segment_val_macro_f1": f_only, "without_this_segment_val_macro_f1": f_wo,
                      "drop_when_removed": base - f_wo})
        print(f"  refit {seg_name(a, b):8s} only={f_only:.4f}  without={f_wo:.4f}", flush=True)

    top_perm = max(coarse, key=lambda r: r["perm_drop_mean"])["segment"]
    top_imp = max(coarse, key=lambda r: r["impurity_share"])["segment"]
    top_only = max(refit, key=lambda r: r["only_this_segment_val_macro_f1"])["segment"]
    top_removed = max(refit, key=lambda r: r["drop_when_removed"])["segment"]
    importance = {"baseline_val_macro_f1": base, "n_repeats": N_REPEATS, "seed": SEED, "coarse": coarse, "fine": fine, "refit": refit,
                  "most_important_coarse": {"impurity": top_imp, "permutation": top_perm, "refit_only": top_only, "refit_removed": top_removed},
                  "all_methods_agree_on_first_segment": len({top_imp, top_perm, top_only, top_removed}) == 1 and top_imp == seg_name(*COARSE[0])}

    # ---------------- leakage audit
    X_tr, y_tr, X_te, y_te = _load_data()
    def keys(X):
        Xc = np.ascontiguousarray(X)
        return Xc.view(np.dtype((np.void, Xc.dtype.itemsize * Xc.shape[1]))).ravel()
    ktr, kte = keys(X_tr), keys(X_te)
    utr, ctr = np.unique(ktr, return_counts=True)
    ute, cte = np.unique(kte, return_counts=True)
    te_in_tr = np.isin(kte, utr)
    lab = {k.tobytes(): int(v) for k, v in zip(ktr, y_tr)}
    agree = [lab[k.tobytes()] == int(v) for k, v in zip(kte[te_in_tr], y_te[te_in_tr])]
    ptr = np.bincount(y_tr, minlength=5) / len(y_tr)
    pte = np.bincount(y_te, minlength=5) / len(y_te)
    audit = {"n_train": int(len(y_tr)), "n_test": int(len(y_te)), "patient_id_available": False,
             "duplicate_rows_within_train": int((ctr - 1).sum()), "duplicate_rows_within_test": int((cte - 1).sum()),
             "test_rows_identical_to_a_train_row": int(te_in_tr.sum()), "share_of_test": float(te_in_tr.mean()),
             "label_agreement_of_cross_duplicates": float(np.mean(agree)) if agree else None,
             "cross_duplicates_by_class": dict(zip(CLASS_NAMES, np.bincount(y_te[te_in_tr], minlength=5).tolist())),
             "class_share_train": dict(zip(CLASS_NAMES, ptr.tolist())), "class_share_test": dict(zip(CLASS_NAMES, pte.tolist())),
             "max_abs_share_difference": float(np.abs(ptr - pte).max())}
    print("audit:", {k: v for k, v in audit.items() if not isinstance(v, dict)})
    save_json({"env": env_meta(), "importance": importance, "leakage_audit": audit}, "importance_audit.json")


if __name__ == "__main__":
    main()

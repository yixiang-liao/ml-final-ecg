"""S8 - supplementary figures (S1-S5) from outputs/results_supplement.json. English labels, same style as the notebook.

Every plotted value is read from the JSON. Uncertainty shown is named in each figure:
  S1  95 % percentile bootstrap interval, resampling unit = test beat (B = 2,000)
  S2  individual subset seeds (n = 5) and their mean
  S3  individual training seeds (n = 5), mean +/- 1 SD
  S4  mean +/- 1 SD over 10 permutation repeats
"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import FIG_DIR, OUT_DIR

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, GREY, LIGHT = "#191919", "#666666", "#c2c2c2"
mpl.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 150, "font.size": 10,
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": LIGHT, "axes.labelcolor": INK, "axes.titleweight": "bold",
    "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": GREY, "ytick.color": GREY, "text.color": INK, "legend.frameon": False,
})
S = json.load(open(OUT_DIR / "results_supplement.json", encoding="utf-8"))
R = json.load(open(OUT_DIR / "results.json", encoding="utf-8"))
ASPECT = {}
SLIDE = False   # True while the slide variants are drawn: same data, wording without the first-run / revision vocabulary


def FS(w, h):
    """figure size; slide variants are drawn smaller so that text is larger relative to the plot (projected, read from a distance)"""
    k = 0.8 if SLIDE else 1.0
    return (w * k, h * k)


def T(report, slide):
    return slide if SLIDE else report


def ttl(t):
    """figure title; the slide variant drops the 'Fig Sx.' prefix"""
    import re
    return re.sub(r"^Fig S\d+\.\s*", "", t) if SLIDE else t


def save(fig, name):
    if SLIDE:
        name = name.replace("_revised.png", ".png").replace(".png", "_slide.png")
    path = FIG_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    from PIL import Image
    with Image.open(path) as im:
        ASPECT[name] = im.size[0] / im.size[1]
    print("saved", name, f"aspect {ASPECT[name]:.3f}")


SHORT = {"1D-CNN (Flatten, unweighted)": "1D-CNN (Flatten)", "1D-CNN (GAP, spec)": "1D-CNN (GAP, spec)"}


def fig_s1():
    B = S["bootstrap"]; pm = B["per_model"]; rank = B["ranking"][::-1]
    fig, axes = plt.subplots(1, 2, figsize=FS(13.2, 5.6), gridspec_kw={"width_ratios": [1.55, 1]}, sharey=True)
    ax = axes[0]
    y = np.arange(len(rank))
    best = B["ranking"][0]
    lo, hi = pm[best]["macro_f1"]["ci95"]
    ax.axvspan(lo, hi, color=SERIES[0], alpha=0.10, lw=0)
    for i, m in enumerate(rank):
        s = pm[m]["macro_f1"]; ch = S["final"][m].get("config_changed", False)
        ch = ch and not SLIDE
        col = SERIES[1] if ch else SERIES[0]
        ax.errorbar(s["point"], i, xerr=[[s["point"] - s["ci95"][0]], [s["ci95"][1] - s["point"]]], fmt="s" if ch else "o",
                    color=col, ecolor=col, elinewidth=2, capsize=4, ms=8, mec="white", mew=1.2, zorder=3)
        ax.text(s["ci95"][1] + 0.012, i, f"{s['point']:.3f}  [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]", va="center", fontsize=9)
    ax.set_yticks(y, [SHORT.get(m, m) for m in rank])
    ax.set_xlim(0.28, 1.12); ax.set_xlabel("Test Macro-F1 (5 classes)")
    ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    band = plt.Rectangle((0, 0), 1, 1, color=SERIES[0], alpha=0.10, label="interval of the top-ranked model")
    ax.legend(handles=[band] if SLIDE else
              [Line2D([], [], marker="o", color=SERIES[0], ls="", ms=8, mec="white", label="configuration as in first run"),
               Line2D([], [], marker="s", color=SERIES[1], ls="", ms=8, mec="white", label="re-tuned on validation, re-tested"), band],
              loc="lower right", fontsize=8.5)
    ax.set_title("Macro-F1 with 95% bootstrap interval")
    ax = axes[1]
    for i, m in enumerate(rank):
        a, b = pm[m]["macro_f1"], pm[m]["macro_f1_4class"]
        ax.plot([b["point"], a["point"]], [i, i], color=LIGHT, lw=2, zorder=1)
        ax.errorbar(b["point"], i, xerr=[[b["point"] - b["ci95"][0]], [b["ci95"][1] - b["point"]]], fmt="D", mfc="white", color=SERIES[2],
                    ecolor=SERIES[2], elinewidth=1.5, capsize=3, ms=7, mew=1.6, zorder=3)
        ax.plot(a["point"], i, "o", color=GREY, ms=6, zorder=2)
        ax.text(min(b["ci95"][0], a["point"]) - 0.012, i, f"{b['point']:.3f}", va="center", ha="right", fontsize=9, color=INK)
    ax.set_xlim(0.12, 1.0); ax.set_xlabel("Test Macro-F1")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Line2D([], [], marker="o", color=GREY, ls="", ms=6, label="5 classes"),
                       Line2D([], [], marker="D", color=SERIES[2], mfc="white", ls="", ms=7, mew=1.6, label="4 classes (Q left out), 95% interval")],
              loc="upper left", fontsize=8.5)
    ax.set_title("Sensitivity: without the paced class Q")
    fig.suptitle(ttl(f"Fig S1. Test Macro-F1 with beat-level bootstrap intervals (B = {B['method']['B']:,}; random beat split, so an optimistic upper bound)"),
                 fontweight="bold", fontsize=11.5)
    fig.tight_layout()
    save(fig, "S1_test_macro_f1_ci.png")


def fig_s2():
    D = S["svm_decomposition"]
    fig, axes = plt.subplots(1, 2, figsize=FS(12.5, 4.8), sharey=True)
    titles = {"default": "Default setting", "tuned": "Setting chosen on validation"}
    for ax, cfg in zip(axes, ("default", "tuned")):
        d = D[cfg]; sm = d["summary"]
        p = d["params"]
        nat_n = [sm[a]["n_train"] for a in ("natural", "natural_30k", "full")]
        nat_f = [sm[a]["val_macro_f1_mean"] for a in ("natural", "natural_30k", "full")]
        ax.plot(nat_n, nat_f, "-", color=SERIES[0], lw=2, zorder=2)
        for arm, col, mk in (("natural", SERIES[0], "o"), ("capped", SERIES[1], "s")):
            v = [r["val_macro_f1"] for r in d["runs"] if r["arm"] == arm]
            xj = sm[arm]["n_train"] * (1.0 + 0.035 * np.linspace(-1, 1, len(v)))
            ax.plot(xj, v, mk, color=col, ms=5, alpha=0.45, mec="none", zorder=3)
        ax.plot(nat_n, nat_f, "o", color=SERIES[0], ms=9, mec="white", mew=1.4, zorder=4, label="original class proportions")
        ax.plot([sm["capped"]["n_train"]], [sm["capped"]["val_macro_f1_mean"]], "s", color=SERIES[1], ms=9, mec="white", mew=1.4, zorder=4,
                label="capped at 3,000 per class (rebalanced)")
        for n_, f_ in zip(nat_n, nat_f):
            ax.annotate(f"{f_:.3f}", (n_, f_), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
        ax.annotate(f"{sm['capped']['val_macro_f1_mean']:.3f}", (sm["capped"]["n_train"], sm["capped"]["val_macro_f1_mean"]),
                    xytext=(0, -16), textcoords="offset points", ha="center", fontsize=9, color=SERIES[1])
        ax.set_xscale("log"); ax.set_xticks(nat_n, [f"{n_:,}" for n_ in nat_n]); ax.minorticks_off()
        ax.set_xlim(8500, 100000)
        ax.set_xlabel("Training beats (log scale)")
        g = p["gamma"] if isinstance(p["gamma"], str) else f"{p['gamma']:.4f}"
        ax.set_title(f"{titles[cfg]}\nC = {p['C']:g}, gamma = {g}, class weight = {p['class_weight']}", fontsize=10)
    axes[0].set_ylabel("Validation Macro-F1")
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle(ttl("Fig S2. SVM-RBF: data volume and class proportions separated (validation; small dots = 5 subset seeds, large = mean)"),
                 fontweight="bold", fontsize=11.5)
    fig.tight_layout()
    save(fig, "S2_svm_decomposition.png")


ARCH_LABEL = {"gap_36k": "GAP\n36k", "gap_wide_65k": "GAP wide\n65k", "flatten_narrow_36k": "Flatten narrow\n36k", "flatten_65k": "Flatten\n65k"}
ARCH_ORDER = ["gap_36k", "gap_wide_65k", "flatten_narrow_36k", "flatten_65k"]
ARCH_STYLE = {"gap_36k": (SERIES[1], "o", "-"), "gap_wide_65k": (SERIES[1], "s", "--"),
              "flatten_narrow_36k": (SERIES[0], "s", "--"), "flatten_65k": (SERIES[0], "o", "-")}
W_ORDER = ["none", "sqrt", "balanced"]
W_LABEL = {"none": "none", "sqrt": "sqrt(balanced)", "balanced": "balanced"}


def fig_s3():
    C = S["cnn"]
    cell = {(c["protocol"], c["arch"], c["weight_mode"], c["lr"]): c for c in C["cells"]}
    fig, axes = plt.subplots(1, 3, figsize=FS(15.5, 4.9), sharey=True, gridspec_kw={"width_ratios": [1.25, 1, 1]})
    # panel A: architecture, unweighted, both learning rates
    ax = axes[0]
    for j, (lr, col) in enumerate(((1e-3, GREY), (3e-4, SERIES[2]))):
        for i, a in enumerate(ARCH_ORDER):
            c = cell[("long", a, "none", lr)]["val_macro_f1"]
            x = i + (j - 0.5) * 0.3
            ax.plot(np.full(c["n"], x) + np.linspace(-0.05, 0.05, c["n"]), c["values"], "o", color=col, ms=4, alpha=0.45, mec="none")
            ax.errorbar(x, c["mean"], yerr=c["sd"], fmt="o", color=col, ms=8, mec="white", mew=1.2, capsize=4, elinewidth=1.8,
                        label=f"lr = {lr:g}" if i == 0 else None, zorder=3)
            ax.annotate(f"{c['mean']:.3f}", (x, c["mean"] + c["sd"]), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8.5)
    for i, a in ((0, "gap_36k"), (3, "flatten_65k")):
        c = cell[("orig", a, "none", 1e-3)]["val_macro_f1"]
        ax.errorbar(i - 0.42, c["mean"], yerr=c["sd"], fmt="D", mfc="white", color=GREY, ms=7, mew=1.5, capsize=3, elinewidth=1.2,
                    label="short protocol (<= 20 epochs, patience 4)" if i == 0 else None, zorder=3)
    ax.set_xticks(range(4), [ARCH_LABEL[a] for a in ARCH_ORDER]); ax.set_xlim(-0.75, 3.5)
    ax.set_ylabel("Validation Macro-F1 (best epoch)")
    ax.set_title("A. Pooling vs parameter count (no class weights)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", visible=False)
    # panels B, C: class weights at each learning rate
    for ax, lr, tag in zip(axes[1:], (1e-3, 3e-4), ("B", "C")):
        for a in ARCH_ORDER:
            col, mk, ls = ARCH_STYLE[a]
            m = [cell[("long", a, w, lr)]["val_macro_f1"]["mean"] for w in W_ORDER]
            sd = [cell[("long", a, w, lr)]["val_macro_f1"]["sd"] for w in W_ORDER]
            ax.errorbar(range(3), m, yerr=sd, fmt=mk + ls, color=col, ms=7, mec="white", mew=1.1, capsize=3, lw=1.8, elinewidth=1.2,
                        label=ARCH_LABEL[a].replace("\n", " "))
        ax.set_xticks(range(3), [W_LABEL[w] for w in W_ORDER]); ax.set_xlim(-0.3, 2.3)
        ax.set_xlabel("Class weights in the loss")
        ax.set_title(f"{tag}. Class weights, lr = {lr:g}")
        ax.grid(axis="x", visible=False)
    axes[2].legend(loc="lower left", fontsize=8.5)
    n = len(C["seeds"])
    fig.suptitle(ttl(f"Fig S3. 1D-CNN controls on validation: {n} training seeds per setting, mean +/- 1 SD (<= 60 epochs, patience 10)"),
                 fontweight="bold", fontsize=11.5)
    fig.tight_layout()
    save(fig, "S3_cnn_ablation.png")


def fig_s4():
    I = S["importance"]
    fig = plt.figure(figsize=FS(13.5, 5.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1])
    fine = I["fine"]
    x = np.arange(len(fine)); lab = [f"{r['t_start_s']:.2f}" for r in fine]
    ax1 = fig.add_subplot(gs[0, 0]); ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax1.bar(x, [r["impurity_share"] for r in fine], color=SERIES[0], width=0.7)
    ax1.set_ylabel("Share of Gini importance"); ax1.set_title(T("Impurity importance per 20-sample segment (built-in, from training data)", "Impurity importance per 20-sample segment (training data)"))
    ax2.bar(x, [r["perm_drop_mean"] for r in fine], yerr=[r["perm_drop_sd"] for r in fine], color=SERIES[1], width=0.7, capsize=3,
            error_kw={"ecolor": GREY, "lw": 1.1})
    ax2.set_ylabel(T("Macro-F1 drop", "Macro-F1 drop (mean, 1 SD)"))
    ax2.set_title(T(f"Grouped permutation importance (validation, {I['n_repeats']} repeats, bar = mean, whisker = 1 SD)",
                    f"Grouped permutation importance (validation, {I['n_repeats']} repeats)"))
    ax2.set_xticks(x, lab); ax2.set_xlabel("Segment start (s after the R peak; each segment = 0.16 s)")
    plt.setp(ax1.get_xticklabels(), visible=False)
    for ax in (ax1, ax2):
        ax.axvline(1.5, color=GREY, ls="--", lw=1); ax.grid(axis="x", visible=False)
    ax1.text(1.55, ax1.get_ylim()[1] * 0.9, "first 40 samples | rest", fontsize=8.5, color=GREY)
    ax = fig.add_subplot(gs[:, 1])
    rf = I["refit"]; xx = np.arange(len(rf)); w = 0.36
    b1 = ax.bar(xx - w / 2, [r["only_this_segment_val_macro_f1"] for r in rf], w - 0.03, color=SERIES[0], label="trained on this segment only")
    b2 = ax.bar(xx + w / 2, [r["without_this_segment_val_macro_f1"] for r in rf], w - 0.03, color=SERIES[2], label="trained without this segment")
    for b_ in (b1, b2):   # value inside the bar top, clear of the baseline line
        ax.bar_label(b_, fmt="%.3f", fontsize=8.5, padding=-13, color="white", fontweight="bold")
    ax.axhline(I["baseline_val_macro_f1"], color=GREY, ls="--", lw=1, label=f"all 187 samples: {I['baseline_val_macro_f1']:.3f}")
    names = [f"samples {r['segment']}\n({c['t_start_s']:.2f}-{c['t_end_s']:.2f} s)" for r, c in zip(rf, I["coarse"])]
    ax.set_xticks(xx, names); ax.set_ylim(0, 1.3); ax.set_ylabel("Validation Macro-F1"); ax.set_title("Random forest refit on parts of the beat")
    ax.legend(loc="upper center", fontsize=8.5, ncol=1); ax.grid(axis="x", visible=False)
    fig.suptitle(ttl("Fig S4. Is the start of the beat really the most informative part? Three checks that do not use impurity importance"),
                 fontweight="bold", fontsize=11.5)
    fig.tight_layout()
    save(fig, "S4_segment_importance.png")


def fig_s5():
    sel = S["selection"]
    fig, axes = plt.subplots(1, 4, figsize=FS(17, 4.4), gridspec_kw={"width_ratios": [1, 1.25, 1, 1]})
    ax = axes[0]
    for cw, col, mk in (("none", SERIES[0], "o"), ("balanced", SERIES[1], "s")):
        rows = sorted((r for r in sel["lr"]["grid"] if r["class_weight"] == cw), key=lambda r: r["C"])
        ax.plot([r["C"] for r in rows], [r["val_macro_f1"] for r in rows], mk + "-", color=col, lw=2, ms=7, mec="white", label=f"class weight = {cw}")
    s = sel["lr"]["selected"]
    ax.plot([s["C"]], [sel["lr"]["selected_val_macro_f1"]], "o", ms=14, mfc="none", mec=INK, mew=1.5)
    ax.set_xscale("log"); ax.set_xlabel("C (inverse regularisation)"); ax.set_ylabel("Validation Macro-F1"); ax.set_title("Logistic regression")
    ax.legend(fontsize=8.5, loc="center right")
    ax = axes[1]
    depths = [str(r["max_depth"]) for r in sel["dt"]["grid"] if r["class_weight"] == "balanced"]
    for cw, col, mk in (("none", SERIES[0], "o"), ("balanced", SERIES[1], "s")):
        rows = [r for r in sel["dt"]["grid"] if r["class_weight"] == cw]
        ax.plot(depths, [r["val_macro_f1"] for r in rows], mk + "-", color=col, lw=2, ms=7, mec="white", label=f"class weight = {cw}")
    s = sel["dt"]["selected"]
    ax.plot([depths.index(str(s["max_depth"]))], [sel["dt"]["selected_val_macro_f1"]], "o", ms=14, mfc="none", mec=INK, mew=1.5)
    ax.set_xlabel("max_depth"); ax.set_title("Decision tree"); ax.legend(fontsize=8.5, loc="lower right")
    Cs, gms = sel["svm"]["C_list"], sel["svm"]["gamma_multipliers"]
    vals = [r["val_macro_f1"] for r in sel["svm"]["grid"]]
    for ax, cw in zip(axes[2:], ("balanced", "none")):
        M = np.array([[next(r["val_macro_f1"] for r in sel["svm"]["grid"] if r["C"] == C and r["gamma_x_scale"] == g and r["class_weight"] == cw)
                       for g in gms] for C in Cs])
        im = ax.imshow(M, cmap="Blues", vmin=min(vals) - 0.02, vmax=max(vals), aspect="auto")
        for i in range(len(Cs)):
            for j in range(len(gms)):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=9, color="white" if M[i, j] > (min(vals) + max(vals)) / 2 else INK)
        ax.set_xticks(range(len(gms)), [f"{g:g}x" for g in gms]); ax.set_yticks(range(len(Cs)), [f"{C:g}" for C in Cs])
        ax.set_xlabel("gamma (multiple of 'scale')"); ax.set_ylabel("C"); ax.set_title(f"SVM-RBF subset, class weight = {cw}")
        ax.grid(False)
        s = sel["svm"]["selected"]
        if s["class_weight"] == cw:
            ax.add_patch(plt.Rectangle((gms.index(s["gamma_x_scale"]) - 0.5, Cs.index(s["C"]) - 0.5), 1, 1, fill=False, ec=INK, lw=2))
    fig.suptitle(T("Fig S5. Settings chosen on validation data for the three models revisited (circle / box = chosen)",
                   "Settings chosen on validation data (circle / box = chosen)"), fontweight="bold", fontsize=11.5)
    fig.tight_layout()
    save(fig, "S5_selection_grids.png")


CLASS_NAMES = ["N", "S", "V", "F", "Q"]


def fig_s6():
    """Revised version of Fig 15 (first-run notebook figure) with the re-tuned LR / SVM models."""
    import seaborn as sns
    F, rank = S["final"], S["ranking"]
    fig, axes = plt.subplots(3, 3, figsize=FS(15, 14))
    for ax, m in zip(axes.ravel(), rank):
        cm = np.array(F[m]["confusion_matrix"]); cmn = cm / cm.sum(1, keepdims=True)
        sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, cbar=False, square=True, linewidths=1.5, linecolor="white",
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, annot_kws={"fontsize": 9}, ax=ax)
        tag = "  (re-tuned)" if F[m].get("config_changed") and not SLIDE else ""
        ax.set_title(f"{SHORT.get(m, m)}{tag}\nMacro-F1 = {F[m]['macro_f1']:.3f}", fontsize=10)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.suptitle(T("Fig S6. Confusion matrices on the test set, row-normalised (diagonal = recall), revised model set, sorted by Macro-F1",
                   "Confusion matrices on the test set, row-normalised (diagonal = recall), sorted by Macro-F1"),
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "S6_confusion_matrices_revised.png")


def fig_s7():
    """Revised version of Fig 17."""
    import seaborn as sns
    F, rank = S["final"], S["ranking"]
    M = np.array([[F[m]["per_class"][c]["f1"] for c in CLASS_NAMES] + [F[m]["macro_f1"]] for m in rank])
    fig, ax = plt.subplots(figsize=FS(9.4, 5.5))
    labels = [SHORT.get(m, m) + (" *" if F[m].get("config_changed") and not SLIDE else "") for m in rank]
    sns.heatmap(M, annot=True, fmt=".3f", cmap="Blues", vmin=0, vmax=1, linewidths=2, linecolor="white", cbar_kws={"label": "F1 score"},
                xticklabels=CLASS_NAMES + ["Macro-F1"], yticklabels=labels, ax=ax)
    ax.axvline(5, color="white", lw=6)
    ax.set_xlabel(T("Class   (* = re-tuned on validation, re-tested)", "Class")); ax.set_ylabel("")
    ax.set_title(T("Fig S7. Per-class F1 on the test set, revised model set (rows sorted by Macro-F1)", "Per-class F1 on the test set (rows sorted by Macro-F1)"))
    save(fig, "S7_per_class_f1_revised.png")


def fig_s8():
    """Revised version of Fig 19: training time, measured in the supplementary run on the same machine."""
    from matplotlib.patches import Patch
    F = S["final"]
    rank = sorted(S["ranking"], key=lambda m: F[m]["train_time_s"])
    t = [F[m]["train_time_s"] for m in rank]
    gpu = [str(F[m]["device"]).startswith("GPU") for m in rank]
    fig, ax = plt.subplots(figsize=FS(10, 5))
    bars = ax.barh([SHORT.get(m, m) for m in rank], t, color=[SERIES[1] if g else SERIES[0] for g in gpu], height=0.6)
    for b, v, m in zip(bars, t, rank):
        ax.text(v * 1.12, b.get_y() + b.get_height() / 2, (f"{v:,.2f} s" if v < 60 else f"{v / 60:,.1f} min") + f"   F1 {F[m]['macro_f1']:.3f}",
                va="center", fontsize=8.5)
    ax.set_xscale("log"); ax.set_xlabel("Training time on the full training set (seconds, log scale)")
    ax.set_xlim(min(t) / 3, max(t) * 40)
    ax.grid(axis="y", visible=False)
    gpu_name = S["meta"]["env"].get("gpu", "GPU").replace("NVIDIA GeForce ", "")
    cpu_name = f"CPU ({S['meta']['env']['cpu_threads']} threads; SVM and tree use one)"
    ax.legend(handles=[Patch(color=SERIES[0], label=cpu_name), Patch(color=SERIES[1], label=f"GPU ({gpu_name})")], loc="lower right", fontsize=8.5)
    ax.set_title(T("Fig S8. Training time on this machine, revised model set (not comparable across hardware)", "Training time on this machine (not comparable across hardware)"))
    save(fig, "S8_train_time_revised.png")


def fig_s9():
    """Confusion matrix of the model with the highest point estimate (counts, with row-normalised shading)."""
    import seaborn as sns
    best = S["best_model"]; cm = np.array(S["final"][best]["confusion_matrix"]); cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=FS(6.6, 5.6))
    ann = np.array([[f"{cm[i, j]:,}\n{cmn[i, j]:.1%}" for j in range(5)] for i in range(5)])
    sns.heatmap(cmn, annot=ann, fmt="", cmap="Blues", vmin=0, vmax=1, cbar_kws={"label": "Share of the true class (recall on the diagonal)"},
                square=True, linewidths=1.5, linecolor="white", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, annot_kws={"fontsize": 9.5}, ax=ax)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title(f"{SHORT.get(best, best)} on the test set\n(highest Macro-F1 point estimate: {S['final'][best]['macro_f1']:.3f})", fontsize=10.5)
    fig.tight_layout()
    save(fig, "S9_rf_confusion_matrix.png")


def fig_s10():
    """Paired bootstrap differences: top-ranked model minus each other model, 95 % percentile interval."""
    B = S["bootstrap"]; pairs = B["vs_best"][::-1]; best = B["ranking"][0]
    fig, ax = plt.subplots(figsize=FS(9.2, 5.4))
    ax.axvline(0, color=INK, lw=1.2)
    for i, p_ in enumerate(pairs):
        col = SERIES[1] if not p_["ci95_excludes_zero"] else (SERIES[3] if not p_["simultaneous_excludes_zero"] else SERIES[0])
        ax.errorbar(p_["point"], i, xerr=[[p_["point"] - p_["ci95"][0]], [p_["ci95"][1] - p_["point"]]], fmt="o", color=col, ecolor=col,
                    elinewidth=2.2, capsize=4, ms=8, mec="white", mew=1.2, zorder=3)
        ax.text(p_["ci95"][1] + 0.006, i, f"{p_['point']:+.3f}  [{p_['ci95'][0]:+.3f}, {p_['ci95'][1]:+.3f}]", va="center", fontsize=9)
    ax.set_yticks(range(len(pairs)), [SHORT.get(p_["b"], p_["b"]) for p_ in pairs])
    hi = max(p_["ci95"][1] for p_ in pairs); lo = min(p_["ci95"][0] for p_ in pairs)
    ax.set_xlim(min(lo, 0) - 0.03, hi + 0.2 * (hi - min(lo, 0)) + 0.06)
    ax.set_xlabel(f"Test Macro-F1 of {SHORT.get(best, best)} minus the model on the left (paired bootstrap, B = {B['method']['B']:,})")
    ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    m_ = B["n_comparisons_with_best"]
    ax.legend(handles=[Line2D([], [], marker="o", color=SERIES[1], ls="-", ms=8, mec="white", label="95% interval includes 0"),
                       Line2D([], [], marker="o", color=SERIES[3], ls="-", ms=8, mec="white", label=f"excludes 0 only without correction for {m_} comparisons"),
                       Line2D([], [], marker="o", color=SERIES[0], ls="-", ms=8, mec="white", label=f"excludes 0, also after correction")],
              loc="upper right", fontsize=8.5, title="Shown: unadjusted 95% interval", title_fontsize=8.5)
    ax.set_title(ttl("Fig S10. Paired differences from the top-ranked model (beat-level resampling; real intervals are wider)"), fontsize=10.5)
    fig.tight_layout()
    save(fig, "S10_paired_differences.png")


if __name__ == "__main__":
    only = sys.argv[1:]
    FIGS = (("s1", fig_s1), ("s2", fig_s2), ("s3", fig_s3), ("s4", fig_s4), ("s5", fig_s5), ("s6", fig_s6), ("s7", fig_s7), ("s8", fig_s8),
            ("s9", fig_s9), ("s10", fig_s10))
    for name, fn in FIGS:
        if not only or name in only:
            fn()
    # slide variants of every figure: larger relative text; wording without the first-run / revision vocabulary
    SLIDE = True
    for name, fn in FIGS:
        if not only or name in only:
            fn()
    SLIDE = False
    # width / height ratio of every figure, kept next to the figures (the slide builder outside this repository reads it)
    p = FIG_DIR / "fig_aspect.json"
    a = json.load(open(p, encoding="utf-8"))
    a.update(ASPECT)
    json.dump(a, open(p, "w", encoding="utf-8"), indent=1)
    print("updated", p)

"""S3 - CNN ablation supplement (reviewer point 5). VALIDATION SET ONLY, GPU.

Usage:  python s3_cnn_ablation.py --seed 42        (run once per seed in common.SEEDS)

Questions and the contrasts fixed BEFORE running (so they are not picked after seeing results):
  Q1  Is Flatten > GAP explained by the time axis or by the larger parameter count?
        C1a  flatten_65k  - gap_wide_65k        (same parameter count, time axis kept vs averaged)
        C1b  flatten_narrow_36k - gap_36k       (same parameter count at the small size)
        C1c  gap_wide_65k - gap_36k             (more parameters, pooling unchanged)
  Q2  Is the poor / unstable result with class weights caused by the weights or by lr = 1e-3?
        C2   balanced @ lr 3e-4  -  balanced @ lr 1e-3   (same long patience)
  Q3  Do "extreme" weights hurt, and does an intermediate weight help?
        C3a  sqrt - none ;  C3b  balanced - none ;  C3c  sqrt - balanced      (at the better lr)

Protocols
  orig : lr 1e-3, <= 20 epochs, patience 4  (the notebook's protocol; seed 42 must reproduce results.json)
  long : lr in {1e-3, 3e-4}, <= 60 epochs, patience 10

Outcome: best validation Macro-F1 of the run (the epoch early stopping keeps). Because this is a maximum over a
noisy curve it is optimistic for every configuration alike; we also store the whole validation curve.
Replication unit = training seed (initialisation + batch order + dropout); the data split is fixed.
"""
import argparse
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CNN_ARCHS, CLASS_NAMES, cnn_logits, env_meta, evaluate, load_dev, save_json, to_t, torch_device, train_cnn

PROTOCOLS = {
    "orig": {"lrs": [1e-3], "max_epochs": 20, "patience": 4, "archs": ["gap_36k", "flatten_65k"], "weights": ["none", "balanced"]},
    "long": {"lrs": [1e-3, 3e-4], "max_epochs": 60, "patience": 10, "archs": list(CNN_ARCHS), "weights": ["none", "sqrt", "balanced"]},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    import torch
    D = load_dev()
    dev = torch_device()
    Xv = to_t(D.X_val, dev)
    runs = []
    t0 = time.perf_counter()
    for pname, P in PROTOCOLS.items():
        for arch in P["archs"]:
            pool, channels = CNN_ARCHS[arch]
            for wm in P["weights"]:
                for lr in P["lrs"]:
                    t = time.perf_counter()
                    model, hist, best_ep, n_params = train_cnn(
                        D.X_tr, D.y_tr, D.X_val, D.y_val, pool=pool, channels=channels, weight_mode=wm, lr=lr,
                        max_epochs=3 if args.smoke else P["max_epochs"], patience=P["patience"], seed=args.seed)
                    pred = cnn_logits(model, Xv).argmax(1).cpu().numpy()
                    ev = evaluate(D.y_val, pred)
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    curve = [h["val_macro_f1"] for h in hist]
                    runs.append({
                        "protocol": pname, "arch": arch, "pool": pool, "channels": list(channels), "n_params": n_params,
                        "weight_mode": wm, "lr": lr, "seed": args.seed, "max_epochs": P["max_epochs"], "patience": P["patience"],
                        "best_epoch": best_ep, "epochs_run": len(hist), "hit_max_epochs": len(hist) >= P["max_epochs"],
                        "val_macro_f1": ev["macro_f1"], "val_accuracy": ev["accuracy"],
                        "val_f1": {c: ev["per_class"][c]["f1"] for c in CLASS_NAMES},
                        "val_recall": {c: ev["per_class"][c]["recall"] for c in CLASS_NAMES},
                        "val_curve": curve, "val_loss_curve": [h["val_loss"] for h in hist],
                        # epoch-to-epoch instability of the validation curve
                        "mean_abs_step": float(np.mean(np.abs(np.diff(curve)))) if len(curve) > 1 else 0.0,
                        "time_s": time.perf_counter() - t,
                    })
                    r = runs[-1]
                    print(f"[seed {args.seed}] {pname:4s} {arch:19s} w={wm:8s} lr={lr:.0e}  best_ep={best_ep:2d}/{len(hist):2d}  "
                          f"val F1={r['val_macro_f1']:.4f}  step={r['mean_abs_step']:.4f}  {r['time_s']:.0f}s", flush=True)
    out = {"seed": args.seed, "protocols": PROTOCOLS, "env": env_meta(), "total_time_s": time.perf_counter() - t0, "runs": runs}
    save_json(out, f"cnn_seed{args.seed}{'_smoke' if args.smoke else ''}.json")


if __name__ == "__main__":
    main()

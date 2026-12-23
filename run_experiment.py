#!/usr/bin/env python3
"""Run the full AMC experiment: generate data, train models, evaluate, plot.

Example:
    python run_experiment.py                      # default settings (~18 min on ~1.5 CPU cores)
    python run_experiment.py --quick              # smoke test (~1 min)
    python run_experiment.py --models logreg,mlp  # feature baselines only (fast)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time

import numpy as np

from amc import (FEATURE_NAMES, MODULATIONS, ChannelConfig, DatasetConfig, extract_features,
                 generate_dataset, matched_filter_symbols, to_complex)
from amc import evaluate as ev
from amc import plots
from amc.channel import apply_channel
from amc.signals import generate_waveform
from amc.train import train_cnn, train_feature_model, train_val_split


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-per-class-snr", type=int, default=100, help="training frames per class per SNR")
    p.add_argument("--test-per-class-snr", type=int, default=60, help="test frames per class per SNR")
    p.add_argument("--epochs", type=int, default=12, help="CNN epochs")
    p.add_argument("--feature-epochs", type=int, default=60, help="epochs for logreg / MLP")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    p.add_argument("--models", default="logreg,mlp,cnn", help="comma list from logreg,mlp,cnn")
    p.add_argument("--snr-min", type=int, default=-10)
    p.add_argument("--snr-max", type=int, default=20)
    p.add_argument("--snr-step", type=int, default=2)
    p.add_argument("--frame-len", type=int, default=1024)
    p.add_argument("--sps", type=int, default=8)
    p.add_argument("--cfo-max", type=float, default=5e-5, help="max |CFO| in cycles/sample")
    p.add_argument("--phase-noise", type=float, default=0.005, help="Wiener phase-noise std (rad/sample)")
    p.add_argument("--multipath", action="store_true", help="enable 3-tap Rayleigh multipath")
    p.add_argument("--quick", action="store_true", help="tiny run for smoke testing")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main():
    a = parse_args()
    if a.quick:
        a.train_per_class_snr, a.test_per_class_snr, a.epochs, a.feature_epochs = 12, 8, 2, 15
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()

    ch = ChannelConfig(cfo_max=a.cfo_max, phase_noise_std=a.phase_noise, multipath=a.multipath)
    cfg = DatasetConfig(n_samples=a.frame_len, sps=a.sps, snrs=tuple(range(a.snr_min, a.snr_max + 1, a.snr_step)),
                        channel=ch)
    classes = list(cfg.mods)
    nc = len(classes)

    # Train and test sets come from different seeds -> independent random draws.
    t0 = time.time()
    X, y, snr = generate_dataset(a.train_per_class_snr, cfg, seed=a.seed)
    Xte, yte, snrte = generate_dataset(a.test_per_class_snr, cfg, seed=a.seed + 1000)
    tr, va = train_val_split(len(y), 0.1, a.seed)
    t_gen = time.time() - t0
    print(f"data: train {len(tr)}  val {len(va)}  test {len(yte)} frames of {a.frame_len} samples "
          f"({t_gen:.1f}s)", flush=True)

    feats_needed = any(m in models for m in ("logreg", "mlp"))
    t_feat = 0.0
    if feats_needed:
        t0 = time.time()
        F = extract_features(to_complex(X), cfg.sps, cfg.beta, cfg.span)
        Fte = extract_features(to_complex(Xte), cfg.sps, cfg.beta, cfg.span)
        t_feat = time.time() - t0
        print(f"features: {F.shape[1]} per frame ({t_feat:.1f}s)", flush=True)

    results, preds, info, trained = {}, {}, {}, {}
    for m in models:
        print(f"training {m} ...", flush=True)
        if m in ("logreg", "mlp"):
            model, inf = train_feature_model(m, F[tr], y[tr], F[va], y[va], nc, a.feature_epochs, a.seed, a.verbose)
            p = model.predict(Fte)
        elif m == "cnn":
            model, inf = train_cnn(X[tr], y[tr], X[va], y[va], nc, a.epochs, a.seed, verbose=True)
            p = model.predict(Xte)
        else:
            raise SystemExit(f"unknown model {m}")
        trained[m], preds[m], info[m] = model, p, inf
        results[m] = ev.accuracy_by_snr(yte, p, snrte)
        s = ev.summary(results[m])
        print(f"  {m}: mean acc {s['mean_acc_all_snr']*100:.1f}%  0dB {s['acc_at_0dB']*100:.1f}%  "
              f"10dB {s['acc_at_10dB']*100:.1f}%  20dB {s['acc_at_20dB']*100:.1f}%  "
              f"(train {inf['train_time_s']}s)", flush=True)

    # ------------------------------------------------------------- outputs
    snrs = sorted(results[models[0]])
    with open(os.path.join(a.out, "accuracy_vs_snr.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["snr_db"] + models)
        for s in snrs:
            w.writerow([s] + [f"{results[m][s]:.4f}" for m in models])

    per_class = {}
    with open(os.path.join(a.out, "per_class_accuracy.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "class"] + [f"{s}dB" for s in snrs])
        for m in models:
            ss, mat = ev.per_class_accuracy_by_snr(yte, preds[m], snrte, nc)
            per_class[m] = (ss, mat)
            for c in range(nc):
                w.writerow([m, classes[c]] + [f"{v:.4f}" for v in mat[c]])

    cm_snrs = [s for s in (0, 10) if s in snrs]
    confusions = {}
    for m in models:
        cms = {s: ev.confusion_matrix(yte[snrte == s], preds[m][snrte == s], nc) for s in cm_snrs}
        confusions[m] = {str(s): np.round(cm, 4).tolist() for s, cm in cms.items()}
        plots.plot_confusions(cms, classes, m, os.path.join(a.out, f"confusion_{m}.png"))

    plots.plot_accuracy_vs_snr(results, os.path.join(a.out, "accuracy_vs_snr.png"))
    plots.plot_per_class(per_class, classes, os.path.join(a.out, "per_class_accuracy_vs_snr.png"))
    plots.plot_training_curves({m: info[m]["history"] for m in models}, os.path.join(a.out, "training_curves.png"))

    # example frames (separate seed, not used for training or testing)
    rng = np.random.default_rng(a.seed + 7)
    ex = []
    for mod in classes:
        x = apply_channel(generate_waveform(mod, cfg.n_samples, cfg.sps, rng, cfg.beta, cfg.span), 20, ch, rng)
        sym = matched_filter_symbols(x[None, :], cfg.sps, cfg.beta, cfg.span)[0]
        ex.append((mod, x, sym / np.sqrt(np.mean(np.abs(sym) ** 2))))
    plots.plot_constellations(ex, os.path.join(a.out, "example_frames.png"))

    importance = None
    if "mlp" in models:
        hi = snrte >= 0
        base, imp = ev.permutation_importance(trained["mlp"].predict, Fte[hi], yte[hi], np.random.default_rng(a.seed))
        importance = {"baseline_acc_snr_ge_0": base, "drop": dict(zip(FEATURE_NAMES, map(float, imp)))}
        plots.plot_feature_importance(FEATURE_NAMES, imp, os.path.join(a.out, "feature_importance_mlp.png"),
                                      "Permutation importance, feature MLP, test frames with SNR >= 0 dB")
    if feats_needed and 10 in snrs:
        m10 = snrte == 10
        plots.plot_cumulant_scatter(Fte[m10], yte[m10], classes, FEATURE_NAMES.index("|C42|"),
                                    FEATURE_NAMES.index("|C40|"), FEATURE_NAMES, 10,
                                    os.path.join(a.out, "cumulant_scatter_10dB.png"))

    metrics = {
        "config": {**{k: v for k, v in vars(a).items()}, "channel": ch.to_dict(), "classes": classes,
                   "snrs_db": list(cfg.snrs), "beta": cfg.beta, "rrc_span": cfg.span},
        "sizes": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(yte))},
        "timing_s": {"data_generation": round(t_gen, 1), "feature_extraction": round(t_feat, 1),
                     "total": round(time.time() - t_start, 1)},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "machine": platform.machine()},
        "models": {m: {"summary": ev.summary(results[m]), "acc_by_snr": {str(k): v for k, v in results[m].items()},
                       "train_time_s": info[m]["train_time_s"], "n_params": info[m]["n_params"],
                       "epochs": info[m]["epochs"], "history": info[m]["history"],
                       "confusion": confusions[m]} for m in models},
        "feature_importance_mlp": importance,
    }
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    print(f"done in {time.time() - t_start:.1f}s -> {a.out}/", flush=True)


if __name__ == "__main__":
    main()

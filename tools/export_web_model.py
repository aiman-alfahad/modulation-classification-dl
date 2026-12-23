#!/usr/bin/env python3
"""Export the cumulant-feature logistic regression to the static web demo.

Re-creates the exact training set of the default experiment (same seed and
split), retrains the logistic regression (deterministic), checks its test
accuracy against ``results/metrics.json``, and writes into ``docs/``:

* the model (standardiser mean/std, weights, bias) and the accuracy-vs-SNR
  curves, embedded as JSON inside ``docs/index.html`` between marker comments;
* ``docs/reference_frames.json``: a few test frames with the features and
  class probabilities computed by Python, used by ``tools/check_web_demo.js``
  and ``tests/test_web_demo.py`` to verify the JavaScript port.

Usage:  python tools/export_web_model.py
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from amc import FEATURE_NAMES, DatasetConfig, extract_features, generate_dataset, to_complex  # noqa: E402
from amc.evaluate import accuracy_by_snr  # noqa: E402
from amc.models import softmax  # noqa: E402
from amc.train import train_feature_model, train_val_split  # noqa: E402

LABELS = {"logreg": "Cumulant features + logistic regression", "mlp": "Cumulant features + MLP",
          "cnn": "1D-CNN on raw I/Q"}


def model_to_dict(model, classes):
    W, b = model.net.layers[0].W, model.net.layers[0].b
    return {
        "type": "standardiser + multinomial logistic regression",
        "classes": classes,
        "feature_names": list(FEATURE_NAMES),
        "mu": [float(v) for v in model.scaler.mu],
        "sd": [float(v) for v in model.scaler.sd],
        "W": [[float(v) for v in row] for row in W.astype(np.float64)],
        "b": [float(v) for v in b.astype(np.float64)],
    }


def predict_from_dict(d, F):
    z = (F - np.array(d["mu"])) / np.array(d["sd"])
    return softmax(z @ np.array(d["W"]) + np.array(d["b"]))


def replace_marker(html, name, payload):
    pat = re.compile(r"/\*%s_START\*/.*?/\*%s_END\*/" % (name, name), re.S)
    if not pat.search(html):
        raise SystemExit(f"marker {name} not found in index.html")
    return pat.sub(lambda _: f"/*{name}_START*/{payload}/*{name}_END*/", html, count=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default=os.path.join(ROOT, "results", "metrics.json"))
    ap.add_argument("--html", default=os.path.join(ROOT, "docs", "index.html"))
    args = ap.parse_args()

    metrics = json.load(open(args.metrics))
    c = metrics["config"]
    cfg = DatasetConfig(n_samples=c["frame_len"], sps=c["sps"],
                        snrs=tuple(range(c["snr_min"], c["snr_max"] + 1, c["snr_step"])))
    cfg.channel.cfo_max, cfg.channel.phase_noise_std, cfg.channel.multipath = c["cfo_max"], c["phase_noise"], c["multipath"]
    classes = list(cfg.mods)

    print("regenerating training data ...", flush=True)
    X, y, _ = generate_dataset(c["train_per_class_snr"], cfg, seed=c["seed"])
    tr, va = train_val_split(len(y), 0.1, c["seed"])
    F = extract_features(to_complex(X), cfg.sps, cfg.beta, cfg.span)
    model, _ = train_feature_model("logreg", F[tr], y[tr], F[va], y[va], len(classes), c["feature_epochs"], c["seed"])
    d = model_to_dict(model, classes)

    print("checking test accuracy against metrics.json ...", flush=True)
    Xte, yte, snrte = generate_dataset(c["test_per_class_snr"], cfg, seed=c["seed"] + 1000)
    Fte = extract_features(to_complex(Xte), cfg.sps, cfg.beta, cfg.span)
    acc = accuracy_by_snr(yte, np.argmax(predict_from_dict(d, Fte), axis=1), snrte)
    ref_acc = {int(k): v for k, v in metrics["models"]["logreg"]["acc_by_snr"].items()}
    max_diff = max(abs(acc[s] - ref_acc[s]) for s in acc)
    print(f"  exported model mean acc {np.mean(list(acc.values()))*100:.2f}%  (max per-SNR diff vs metrics.json: {max_diff:.4f})")

    # reference frames for the JS check
    rng = np.random.default_rng(2026)
    refs = []
    for ci in range(len(classes)):  # one frame per class, alternating 0 dB / 20 dB
        s = (0, 20)[ci % 2]
        idx = np.flatnonzero((yte == ci) & (snrte == s))
        refs.append(int(rng.choice(idx)))
    frames = []
    for i in refs:
        # samples rounded to 6 decimals (keeps the file small); features are computed from the rounded values
        re_, im_ = np.round(Xte[i, 0].astype(np.float64), 6), np.round(Xte[i, 1].astype(np.float64), 6)
        z = (re_ + 1j * im_)[None, :]
        f = extract_features(z, cfg.sps, cfg.beta, cfg.span)[0]
        p = predict_from_dict(d, f[None, :])[0]
        frames.append({"label": classes[int(yte[i])], "snr_db": int(snrte[i]),
                       "re": [round(float(v), 6) for v in re_], "im": [round(float(v), 6) for v in im_],
                       "features": [float(v) for v in f], "probs": [float(v) for v in p]})
    with open(os.path.join(ROOT, "docs", "reference_frames.json"), "w") as fh:
        json.dump({"note": "Test frames + Python features/probabilities for checking the JS port.",
                   "frames": frames}, fh, separators=(",", ":"))

    snrs = sorted(int(k) for k in metrics["models"]["logreg"]["acc_by_snr"])
    acc_payload = {
        "snrs": snrs,
        "models": [{"name": m, "label": LABELS.get(m, m),
                    "acc": [round(metrics["models"][m]["acc_by_snr"][str(s)], 4) for s in snrs]}
                   for m in metrics["models"]],
        "note": "Mean accuracy over all SNRs: " + ", ".join(
            f"{LABELS.get(m, m)} {metrics['models'][m]['summary']['mean_acc_all_snr']*100:.1f}%"
            for m in metrics["models"]) + ". The demo runs the logistic-regression model.",
    }

    def compact(obj):
        def rnd(o):
            if isinstance(o, float):
                return float(f"{o:.7g}")
            if isinstance(o, list):
                return [rnd(v) for v in o]
            if isinstance(o, dict):
                return {k: rnd(v) for k, v in o.items()}
            return o
        return json.dumps(rnd(obj), separators=(",", ":"))

    html = open(args.html).read()
    html = replace_marker(html, "MODEL_JSON", compact(d))
    html = replace_marker(html, "ACC_JSON", json.dumps(acc_payload, separators=(",", ":")))
    open(args.html, "w").write(html)
    # the embedded weights are rounded to 7 significant digits: re-check predictions with the rounded copy
    d_r = json.loads(compact(d))
    agree = np.mean(np.argmax(predict_from_dict(d_r, Fte), 1) == np.argmax(predict_from_dict(d, Fte), 1))
    print(f"  rounded-weight prediction agreement on test set: {agree*100:.2f}%")
    for fr in frames:
        fr["probs"] = [float(v) for v in predict_from_dict(d_r, np.array(fr["features"])[None, :])[0]]
    with open(os.path.join(ROOT, "docs", "reference_frames.json"), "w") as fh:
        json.dump({"note": "Test frames + Python features/probabilities (embedded rounded weights) for checking the JS port.",
                   "frames": frames}, fh, separators=(",", ":"))
    print(f"wrote {args.html} ({os.path.getsize(args.html)/1024:.1f} KB) and docs/reference_frames.json")


if __name__ == "__main__":
    main()

"""Figures (matplotlib, Agg backend)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LABELS = {"logreg": "Cumulant features + logistic regression",
          "mlp": "Cumulant features + MLP",
          "cnn": "1D-CNN on raw I/Q"}


def plot_accuracy_vs_snr(acc, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, a in acc.items():
        s = sorted(a)
        ax.plot(s, [a[k] * 100 for k in s], marker="o", ms=4, label=LABELS.get(name, name))
    ax.set_xlabel("SNR per sample (dB)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    ax.set_title("Overall accuracy vs SNR (8 classes, chance = 12.5%)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusions(cms, classes, model_name, path):
    """cms: dict snr -> normalised confusion matrix."""
    n = len(cms)
    fig, axes = plt.subplots(1, n, figsize=(5.6 * n, 5.2))
    axes = np.atleast_1d(axes)
    for ax, (snr, cm) in zip(axes, cms.items()):
        im = ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(classes, fontsize=8)
        for i in range(len(classes)):
            for j in range(len(classes)):
                if cm[i, j] >= 0.01:
                    ax.text(j, i, f"{cm[i, j]*100:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if cm[i, j] > 0.5 else "black")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{snr:+d} dB  (acc {np.trace(cm)/len(classes)*100:.1f}%)")
    fig.colorbar(im, ax=list(axes), fraction=0.025, pad=0.02)
    fig.suptitle(f"Confusion matrices (%), {LABELS.get(model_name, model_name)}")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_per_class(per_class, classes, path):
    """per_class: dict model -> (snrs, matrix[n_classes, n_snr])."""
    n = len(per_class)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    cmap = plt.get_cmap("tab10")
    for ax, (name, (snrs, mat)) in zip(axes, per_class.items()):
        for c, cls in enumerate(classes):
            ax.plot(snrs, mat[c] * 100, marker=".", color=cmap(c), label=cls)
        ax.set_title(LABELS.get(name, name), fontsize=10)
        ax.set_xlabel("SNR (dB)")
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("Per-class accuracy (%)")
    axes[-1].legend(fontsize=8, loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_constellations(examples, path):
    """examples: list of (name, raw complex frame, matched-filter symbols)."""
    n = len(examples)
    fig, axes = plt.subplots(2, n, figsize=(2.3 * n, 4.9))
    for k, (name, raw, sym) in enumerate(examples):
        ax = axes[0, k]
        ax.plot(raw[:160].real, lw=0.8, label="I")
        ax.plot(raw[:160].imag, lw=0.8, label="Q")
        ax.set_title(name, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax2 = axes[1, k]
        ax2.scatter(sym.real, sym.imag, s=2, alpha=0.6)
        lim = 1.1 * np.max(np.abs(np.concatenate([sym.real, sym.imag])))
        ax2.set_xlim(-lim, lim)
        ax2.set_ylim(-lim, lim)
        ax2.set_aspect("equal")
        ax2.set_xticks([])
        ax2.set_yticks([])
    axes[0, 0].set_ylabel("I/Q, first 160\nsamples (20 sym)", fontsize=8)
    axes[1, 0].set_ylabel("matched-filter\nsymbols", fontsize=8)
    axes[0, 0].legend(fontsize=6, loc="upper right")
    fig.suptitle("Example frames at +20 dB with all impairments (random phase, CFO, phase noise, timing)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_feature_importance(names, imp, path, title):
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.barh(np.array(names)[order], imp[order] * 100)
    ax.set_xlabel("Accuracy drop when feature is shuffled (percentage points)")
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_cumulant_scatter(F, y, classes, idx_x, idx_y, names, snr_db, path):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    cmap = plt.get_cmap("tab10")
    for c, cls in enumerate(classes):
        m = y == c
        ax.scatter(F[m, idx_x], F[m, idx_y], s=8, alpha=0.6, color=cmap(c), label=cls)
    ax.set_xlabel(names[idx_x])
    ax.set_ylabel(names[idx_y])
    ax.set_title(f"Cumulant feature space at {snr_db:+d} dB (test frames)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, markerscale=2)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_training_curves(histories, path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, h in histories.items():
        ep = [r["epoch"] for r in h]
        ax.plot(ep, [r.get("val_acc", np.nan) * 100 for r in h], marker=".", label=LABELS.get(name, name))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)

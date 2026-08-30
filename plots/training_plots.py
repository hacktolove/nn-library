import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _save(fig, save_path):

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path)


def plot_loss_curve(history_df, save_path=None):
    """Line chart of training loss per epoch."""

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(history_df["loss"], color="#3366cc")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    ax.grid(alpha=0.3)

    fig.tight_layout()

    _save(fig, save_path)
    plt.close(fig)

    return fig


def plot_regression_diagnostics(y_true, y_pred, save_path=None):
    """Scatter of predicted vs actual values on the evaluation set."""

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    fig, ax = plt.subplots(figsize=(5, 5))

    ax.scatter(
        y_true, y_pred,
        alpha=0.5, color="#3366cc", edgecolors="none"
    )

    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())

    ax.plot(
        [lo, hi], [lo, hi],
        color="#cc3333", linestyle="--", label="Perfect prediction"
    )

    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Predicted vs Actual")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    _save(fig, save_path)
    plt.close(fig)

    return fig


def plot_confusion_matrix(confusion, class_labels, save_path=None):
    """Heatmap of a confusion matrix."""

    confusion = np.asarray(confusion)
    n_classes = confusion.shape[0]

    fig, ax = plt.subplots(figsize=(5, 5))

    im = ax.imshow(confusion, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = [str(label) for label in class_labels]

    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    threshold = confusion.max() / 2 if confusion.size else 0

    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(
                j, i, str(confusion[i, j]),
                ha="center", va="center",
                color="white" if confusion[i, j] > threshold else "black"
            )

    fig.tight_layout()

    _save(fig, save_path)
    plt.close(fig)

    return fig

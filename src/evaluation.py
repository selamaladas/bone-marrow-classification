from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from src.classes import CLASS_NAMES


def save_history_plot(history: dict, output_dir: str | Path, model_name: str) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.get("accuracy", []), label="Training Accuracy")
    plt.plot(history.get("val_accuracy", []), label="Validation Accuracy")
    plt.title(f"{model_name} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.get("loss", []), label="Training Loss")
    plt.plot(history.get("val_loss", []), label="Validation Loss")
    plt.title(f"{model_name} Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path / f"{model_name}_accuracy_loss.png", dpi=200)
    plt.close()

    save_clean_history_plot(history, output_path, model_name)


def save_clean_history_plot(history: dict, output_path: Path, model_name: str) -> None:
    epochs = range(1, max(len(history.get("accuracy", [])), len(history.get("loss", []))) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    axes[0].plot(epochs, history.get("accuracy", []), marker="o", linewidth=2.2, label="Training")
    axes[0].plot(epochs, history.get("val_accuracy", []), marker="o", linewidth=2.2, label="Validation")
    axes[0].set_title(f"{model_name} Accuracy", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1)
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False)

    axes[1].plot(epochs, history.get("loss", []), marker="o", linewidth=2.2, label="Training")
    axes[1].plot(epochs, history.get("val_loss", []), marker="o", linewidth=2.2, label="Validation")
    axes[1].set_title(f"{model_name} Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)

    fig.savefig(output_path / f"{model_name}_accuracy_loss_clean.png", dpi=300)
    plt.close(fig)


def save_confusion_matrix(y_true, y_pred, output_dir: str | Path, model_name: str) -> None:
    output_path = Path(output_dir)
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))

    plt.figure(figsize=(14, 12))
    sns.heatmap(
        matrix,
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        square=True,
        cbar=True,
    )
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path / f"{model_name}_confusion_matrix.png", dpi=220)
    plt.close()

    pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        output_path / f"{model_name}_confusion_matrix.csv"
    )
    save_clean_confusion_matrices(matrix, output_path, model_name)


def save_clean_confusion_matrices(matrix: np.ndarray, output_path: Path, model_name: str) -> None:
    plt.figure(figsize=(16, 14))
    sns.heatmap(
        matrix,
        cmap="Blues",
        annot=True,
        fmt="d",
        annot_kws={"fontsize": 6},
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        square=True,
        cbar_kws={"label": "Count"},
    )
    plt.title(f"{model_name} Confusion Matrix - Counts", fontweight="bold")
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path / f"{model_name}_confusion_matrix_counts.png", dpi=300)
    plt.close()

    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums != 0)
    plt.figure(figsize=(16, 14))
    sns.heatmap(
        normalized,
        cmap="Blues",
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 6},
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        vmin=0,
        vmax=1,
        square=True,
        cbar_kws={"label": "Row-normalized rate"},
    )
    plt.title(f"{model_name} Confusion Matrix - Normalized", fontweight="bold")
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path / f"{model_name}_confusion_matrix_normalized.png", dpi=300)
    plt.close()


def save_roc_curves(y_true, y_prob, output_dir: str | Path, model_name: str) -> float:
    output_path = Path(output_dir)
    y_true_bin = label_binarize(y_true, classes=list(range(len(CLASS_NAMES))))

    plt.figure(figsize=(12, 10))
    auc_values: dict[str, float] = {}
    for class_index, class_name in enumerate(CLASS_NAMES):
        if y_true_bin[:, class_index].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_true_bin[:, class_index], y_prob[:, class_index])
        class_auc = auc(fpr, tpr)
        auc_values[class_name] = class_auc
        plt.plot(fpr, tpr, linewidth=1.2, label=f"{class_name} AUC={class_auc:.3f}")

    macro_auc = roc_auc_score(
        y_true_bin,
        y_prob,
        average="macro",
        multi_class="ovr",
    )
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.title(f"{model_name} ROC Curves - Macro AUC={macro_auc:.3f}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(output_path / f"{model_name}_roc_curves.png", dpi=220)
    plt.close()

    save_clean_roc_curves(y_true_bin, y_prob, auc_values, macro_auc, output_path, model_name)

    pd.DataFrame(
        [{"Class": class_name, "AUC": value} for class_name, value in auc_values.items()]
    ).to_csv(output_path / f"{model_name}_class_auc.csv", index=False)
    return float(macro_auc)


def save_clean_roc_curves(
    y_true_bin: np.ndarray,
    y_prob: np.ndarray,
    auc_values: dict[str, float],
    macro_auc: float,
    output_path: Path,
    model_name: str,
) -> None:
    plt.figure(figsize=(11, 9))
    for class_index, class_name in enumerate(CLASS_NAMES):
        if class_name not in auc_values:
            continue
        fpr, tpr, _ = roc_curve(y_true_bin[:, class_index], y_prob[:, class_index])
        plt.plot(fpr, tpr, linewidth=1.6, alpha=0.85, label=f"{class_name} ({auc_values[class_name]:.2f})")

    plt.plot([0, 1], [0, 1], color="#555555", linestyle="--", linewidth=1.2, label="Chance")
    plt.title(f"{model_name} ROC Curves | Macro AUC={macro_auc:.3f}", fontweight="bold")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.xlim(0, 1)
    plt.ylim(0, 1.02)
    plt.grid(alpha=0.2)
    plt.legend(title="Class AUC", fontsize=7, title_fontsize=8, ncol=2, frameon=True)
    plt.tight_layout()
    plt.savefig(output_path / f"{model_name}_roc_curve_clean.png", dpi=300)
    plt.close()


def collect_predictions(model, dataset) -> tuple[np.ndarray, np.ndarray]:
    y_true_batches = []
    y_prob_batches = []

    for images, labels in dataset:
        probabilities = model.predict(images, verbose=0)
        y_prob_batches.append(probabilities)
        y_true_batches.append(np.argmax(labels.numpy(), axis=1))

    return np.concatenate(y_true_batches), np.concatenate(y_prob_batches)


def save_classification_outputs(y_true, y_prob, output_dir: str | Path, model_name: str) -> dict:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    y_pred = np.argmax(y_prob, axis=1)
    prediction_frame = pd.DataFrame(y_prob, columns=[f"prob_{class_name}" for class_name in CLASS_NAMES])
    prediction_frame.insert(0, "y_pred", y_pred)
    prediction_frame.insert(0, "y_true", y_true)
    prediction_frame.to_csv(output_path / f"{model_name}_predictions.csv", index=False)
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )
    macro_auc = save_roc_curves(y_true, y_prob, output_path, model_name)
    save_confusion_matrix(y_true, y_pred, output_path, model_name)

    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True,
    )
    pd.DataFrame(report).transpose().to_csv(output_path / f"{model_name}_classification_report.csv")

    metrics = {
        "Model": model_name,
        "Accuracy": float(accuracy),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1-score": float(f1),
        "AUC": float(macro_auc),
    }
    pd.DataFrame([metrics]).to_csv(output_path / f"{model_name}_metrics.csv", index=False)
    return metrics

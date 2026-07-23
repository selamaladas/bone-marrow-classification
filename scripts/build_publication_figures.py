import argparse
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.classes import CLASS_NAMES


def resolve_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def read_model_csv(model_dir: Path, model_name: str, suffix: str) -> Path:
    preferred = model_dir / f"{model_name}_{suffix}"
    if preferred.exists():
        return preferred
    alias = model_dir / suffix
    if alias.exists():
        return alias
    raise FileNotFoundError(preferred)


def save_clean_history(model_dir: Path, model_name: str, output_dir: Path) -> None:
    history_path = read_model_csv(model_dir, model_name, "history.csv")
    history = pd.read_csv(history_path)
    epochs = range(1, len(history) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    axes[0].plot(epochs, history.get("accuracy", []), marker="o", linewidth=2.2, label="Training")
    axes[0].plot(epochs, history.get("val_accuracy", []), marker="o", linewidth=2.2, label="Validation")
    axes[0].set_title("EfficientNetB0 Accuracy", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1)
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False)

    axes[1].plot(epochs, history.get("loss", []), marker="o", linewidth=2.2, label="Training")
    axes[1].plot(epochs, history.get("val_loss", []), marker="o", linewidth=2.2, label="Validation")
    axes[1].set_title("EfficientNetB0 Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)

    fig.savefig(output_dir / "accuracy_loss_clean.png", dpi=300)
    fig.savefig(output_dir / f"{model_name}_accuracy_loss_clean.png", dpi=300)
    plt.close(fig)


def save_clean_confusion_matrices(model_dir: Path, model_name: str, output_dir: Path) -> None:
    matrix_path = read_model_csv(model_dir, model_name, "confusion_matrix.csv")
    matrix = pd.read_csv(matrix_path, index_col=0).reindex(index=CLASS_NAMES, columns=CLASS_NAMES, fill_value=0)
    values = matrix.to_numpy(dtype=int)

    plt.figure(figsize=(16, 14))
    sns.heatmap(
        values,
        cmap="Blues",
        annot=True,
        fmt="d",
        annot_kws={"fontsize": 6},
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        square=True,
        cbar_kws={"label": "Count"},
    )
    plt.title("EfficientNetB0 Confusion Matrix - Counts", fontweight="bold")
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix_counts.png", dpi=300)
    plt.savefig(output_dir / f"{model_name}_confusion_matrix_counts.png", dpi=300)
    plt.close()

    row_sums = values.sum(axis=1, keepdims=True)
    normalized = np.divide(values, row_sums, out=np.zeros_like(values, dtype=float), where=row_sums != 0)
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
    plt.title("EfficientNetB0 Confusion Matrix - Normalized", fontweight="bold")
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix_normalized.png", dpi=300)
    plt.savefig(output_dir / f"{model_name}_confusion_matrix_normalized.png", dpi=300)
    plt.close()


def save_clean_roc(model_dir: Path, model_name: str, output_dir: Path) -> None:
    predictions_path = model_dir / f"{model_name}_predictions.csv"
    if predictions_path.exists():
        predictions = pd.read_csv(predictions_path)
        y_true = predictions["y_true"].to_numpy()
        y_prob = predictions[[f"prob_{class_name}" for class_name in CLASS_NAMES]].to_numpy()
        y_true_bin = label_binarize(y_true, classes=list(range(len(CLASS_NAMES))))

        plt.figure(figsize=(11, 9))
        auc_values = []
        for class_index, class_name in enumerate(CLASS_NAMES):
            if y_true_bin[:, class_index].sum() == 0:
                continue
            fpr, tpr, _ = roc_curve(y_true_bin[:, class_index], y_prob[:, class_index])
            class_auc = auc(fpr, tpr)
            auc_values.append(class_auc)
            plt.plot(fpr, tpr, linewidth=1.6, alpha=0.85, label=f"{class_name} ({class_auc:.2f})")
        title = f"EfficientNetB0 ROC Curves | Macro AUC={np.mean(auc_values):.3f}"
        plt.plot([0, 1], [0, 1], color="#555555", linestyle="--", linewidth=1.2, label="Chance")
        plt.title(title, fontweight="bold")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.grid(alpha=0.2)
        plt.legend(title="Class AUC", fontsize=7, title_fontsize=8, ncol=2, frameon=True)
        plt.tight_layout()
        plt.savefig(output_dir / "roc_curve_clean.png", dpi=300)
        plt.savefig(output_dir / f"{model_name}_roc_curve_clean.png", dpi=300)
        plt.close()
        return

    auc_path = read_model_csv(model_dir, model_name, "class_auc.csv")
    class_auc = pd.read_csv(auc_path).sort_values("AUC", ascending=False)
    plt.figure(figsize=(12, 6))
    sns.barplot(data=class_auc, x="Class", y="AUC", color="#3f7fbf")
    plt.axhline(class_auc["AUC"].mean(), color="#d95f02", linestyle="--", label=f"Mean AUC={class_auc['AUC'].mean():.3f}")
    plt.ylim(0, 1)
    plt.title("EfficientNetB0 Class-wise AUC Summary", fontweight="bold")
    plt.xlabel("Class")
    plt.ylabel("AUC")
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.2)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve_clean.png", dpi=300)
    plt.savefig(output_dir / f"{model_name}_roc_curve_clean.png", dpi=300)
    plt.close()


def copy_table_inputs(model_dir: Path, output_dir: Path, model_name: str) -> None:
    for suffix in ["metrics.csv", "classification_report.csv", "class_auc.csv"]:
        try:
            source = read_model_csv(model_dir, model_name, suffix)
        except FileNotFoundError:
            continue
        shutil.copy2(source, output_dir / source.name)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build publication-style figures for one model.")
    parser.add_argument(
        "--model-dir",
        default="results/REAL_TRAINING_RESULTS/20260523_122936_model_karsilastirma/efficientnetb0",
    )
    parser.add_argument("--model-name", default="efficientnetb0")
    parser.add_argument("--output-dir", default="results/PUBLICATION_FIGURES/efficientnetb0")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model_dir = resolve_path(args.model_dir)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_clean_history(model_dir, args.model_name, output_dir)
    save_clean_confusion_matrices(model_dir, args.model_name, output_dir)
    save_clean_roc(model_dir, args.model_name, output_dir)
    copy_table_inputs(model_dir, output_dir, args.model_name)
    print(output_dir)


if __name__ == "__main__":
    main()

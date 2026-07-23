from __future__ import annotations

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


PACKAGE_DIR = PROJECT_ROOT / "results" / "FINAL_PROJECT_RESULTS"
HYBRID_DIR = PACKAGE_DIR / "hybrid_ai"
OUTPUT_DIR = PACKAGE_DIR / "EXPERIMENTAL_RESULTS"
HYBRID_ORDER = [
    ("efficientnetb0_svm", "EfficientNetB0+SVM"),
    ("efficientnetb0_random_forest", "EfficientNetB0+RF"),
    ("efficientnetb0_adaboost", "EfficientNetB0+AdaBoost"),
    ("efficientnetb0_knn", "EfficientNetB0+kNN"),
    ("efficientnetb0_mlp", "EfficientNetB0+MLP"),
    ("efficientnetb0_naive_bayes", "EfficientNetB0+NB"),
]
MODEL_ORDER = [
    ("efficientnetb0", "EfficientNetB0"),
    ("efficientnetv2b0", "EfficientNetV2B0"),
    ("mobilenetv2", "MobileNetV2"),
    ("densenet121", "DenseNet121"),
    ("resnet50", "ResNet50"),
    ("resnet101", "ResNet101"),
    ("vgg16", "VGG16"),
    ("vgg19", "VGG19"),
    ("inceptionv3", "InceptionV3"),
    ("xception", "Xception"),
    ("custom_cnn", "Proposed Custom Model (Baseline)"),
]


def load_hybrid_comparison() -> pd.DataFrame:
    comparison_path = HYBRID_DIR / "hybrid_model_comparison.csv"
    if not comparison_path.exists():
        raise FileNotFoundError(comparison_path)
    return pd.read_csv(comparison_path).sort_values("Accuracy", ascending=False)


def ordered_hybrid_rows(hybrid_comparison: pd.DataFrame) -> list[tuple[str, str]]:
    available = set(hybrid_comparison["Model"].astype(str))
    return [(model_key, label) for model_key, label in HYBRID_ORDER if model_key in available]


def load_package_sources() -> dict[str, Path]:
    audit_path = PACKAGE_DIR / "final_package_audit.csv"
    if not audit_path.exists():
        return {}

    audit = pd.read_csv(audit_path)
    sources = {}
    display_to_key = {display_name: model_key for model_key, display_name in MODEL_ORDER}
    display_to_key["BM-CustomNet"] = "custom_cnn"
    for _, row in audit.iterrows():
        display_name = str(row.get("Model", "")).strip()
        source = str(row.get("Source", "")).strip()
        if not display_name or not source:
            continue
        model_key = display_to_key.get(display_name)
        if model_key:
            sources[model_key] = PROJECT_ROOT / source
    return sources


def plot_accuracy_loss_graphs() -> list[Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sources = load_package_sources()
    output_paths = []

    for model_key, display_name in MODEL_ORDER:
        source_dir = sources.get(model_key)
        if source_dir is None:
            continue

        history_path = source_dir / f"{model_key}_history.csv"
        if not history_path.exists():
            continue

        history = pd.read_csv(history_path)
        epochs = np.arange(1, len(history) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

        axes[0].plot(epochs, history.get("accuracy", []), marker="o", linewidth=2.2, label="Training Accuracy")
        axes[0].plot(epochs, history.get("val_accuracy", []), marker="o", linewidth=2.2, label="Validation Accuracy")
        axes[0].set_title(f"{display_name} Accuracy", fontweight="bold")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Accuracy")
        axes[0].set_ylim(0, 1)
        axes[0].grid(alpha=0.25)
        axes[0].legend(frameon=True)

        axes[1].plot(epochs, history.get("loss", []), marker="o", linewidth=2.2, label="Training Loss")
        axes[1].plot(epochs, history.get("val_loss", []), marker="o", linewidth=2.2, label="Validation Loss")
        axes[1].set_title(f"{display_name} Loss", fontweight="bold")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss")
        axes[1].grid(alpha=0.25)
        axes[1].legend(frameon=True)

        output_path = OUTPUT_DIR / f"{model_key}_accuracy_loss_publication.png"
        fig.savefig(output_path, dpi=300)
        plt.close(fig)
        output_paths.append(output_path)

    return output_paths


def draw_workflow_box(axis, center_x: float, label: str, color: str) -> None:
    from matplotlib.patches import FancyBboxPatch

    width = 0.145
    height = 0.28
    box = FancyBboxPatch(
        (center_x - width / 2, 0.36),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        linewidth=1.8,
        edgecolor="#263241",
        facecolor=color,
    )
    axis.add_patch(box)
    axis.text(center_x, 0.5, label, ha="center", va="center", fontsize=11, fontweight="bold", wrap=True)


def draw_arrow(axis, start_x: float, end_x: float) -> None:
    axis.annotate(
        "",
        xy=(end_x, 0.5),
        xytext=(start_x, 0.5),
        arrowprops={"arrowstyle": "-|>", "lw": 2.0, "color": "#263241", "shrinkA": 10, "shrinkB": 10},
    )


def plot_methodology_workflow() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "methodology_workflow.png"
    labels = [
        "Image\nDataset",
        "Preprocessing",
        "Feature\nExtraction",
        "Model\nTraining",
        "Classification",
        "Performance\nEvaluation",
    ]
    colors = ["#d9ecff", "#e6f5df", "#fff0cc", "#f4e2ff", "#ffdfe1", "#dde9ff"]
    centers = np.linspace(0.09, 0.91, len(labels))

    fig, axis = plt.subplots(figsize=(15, 3.4))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    for center, label, color in zip(centers, labels, colors):
        draw_workflow_box(axis, float(center), label, color)
    for start, end in zip(centers[:-1], centers[1:]):
        draw_arrow(axis, float(start + 0.08), float(end - 0.08))
    axis.set_title("Methodology Workflow", fontsize=17, fontweight="bold", pad=18)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_hybrid_model_workflow() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "hybrid_model_workflow.png"
    labels = [
        "Input\nImage",
        "CNN Feature\nExtractor",
        "PCA / mRMR",
        "SVM / RF /\nAdaBoost / kNN /\nMLP / NB",
        "Prediction",
    ]
    colors = ["#d9ecff", "#fff0cc", "#e6f5df", "#f4e2ff", "#ffdfe1"]
    centers = np.linspace(0.1, 0.9, len(labels))

    fig, axis = plt.subplots(figsize=(14, 3.4))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    for center, label, color in zip(centers, labels, colors):
        draw_workflow_box(axis, float(center), label, color)
    for start, end in zip(centers[:-1], centers[1:]):
        draw_arrow(axis, float(start + 0.085), float(end - 0.085))
    axis.set_title("Hybrid Model Workflow", fontsize=17, fontweight="bold", pad=18)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_hybrid_roc_comparison(hybrid_comparison: pd.DataFrame) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "hybrid_roc_comparison.png"

    plt.figure(figsize=(11.5, 8.5))
    for model_key, display_name in ordered_hybrid_rows(hybrid_comparison):
        prediction_path = HYBRID_DIR / model_key / f"{model_key}_predictions.csv"
        if not prediction_path.exists():
            continue

        predictions = pd.read_csv(prediction_path)
        probability_columns = [f"prob_{class_name}" for class_name in CLASS_NAMES]
        if not {"y_true", *probability_columns}.issubset(predictions.columns):
            continue

        y_true = predictions["y_true"].to_numpy()
        y_prob = predictions[probability_columns].to_numpy()
        y_true_bin = label_binarize(y_true, classes=list(range(len(CLASS_NAMES))))
        fpr, tpr, _ = roc_curve(y_true_bin.ravel(), y_prob.ravel())
        micro_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, linewidth=2.3, label=f"{display_name} (AUC={micro_auc:.3f})")

    plt.plot([0, 1], [0, 1], color="#60656f", linestyle="--", linewidth=1.2, label="Chance")
    plt.title("ROC Curves of Hybrid Models", fontweight="bold")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.xlim(0, 1)
    plt.ylim(0, 1.02)
    plt.grid(alpha=0.22)
    plt.legend(loc="lower right", frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    return output_path


def plot_hybrid_confusion_grid(hybrid_comparison: pd.DataFrame) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "hybrid_confusion_matrix_comparison.png"

    rows = ordered_hybrid_rows(hybrid_comparison)
    fig, axes = plt.subplots(2, 3, figsize=(21, 14), constrained_layout=True)
    axes = axes.ravel()

    for axis, (model_key, display_name) in zip(axes, rows):
        matrix_path = HYBRID_DIR / model_key / f"{model_key}_confusion_matrix.csv"
        if not matrix_path.exists():
            axis.axis("off")
            continue

        matrix = pd.read_csv(matrix_path, index_col=0).reindex(index=CLASS_NAMES, columns=CLASS_NAMES, fill_value=0)
        values = matrix.to_numpy(dtype=float)
        row_sums = values.sum(axis=1, keepdims=True)
        normalized = np.divide(values, row_sums, out=np.zeros_like(values), where=row_sums != 0)

        sns.heatmap(
            normalized,
            ax=axis,
            cmap="Blues",
            vmin=0,
            vmax=1,
            cbar=False,
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            square=True,
        )
        axis.set_title(display_name, fontweight="bold", fontsize=12)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        axis.tick_params(axis="x", labelrotation=90, labelsize=6)
        axis.tick_params(axis="y", labelrotation=0, labelsize=6)

    for axis in axes[len(rows) :]:
        axis.axis("off")

    fig.suptitle("Confusion Matrices Obtained with Hybrid Models", fontweight="bold", fontsize=17)
    plt.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def main() -> None:
    hybrid_comparison = load_hybrid_comparison()
    methodology_path = plot_methodology_workflow()
    hybrid_workflow_path = plot_hybrid_model_workflow()
    accuracy_loss_paths = plot_accuracy_loss_graphs()
    roc_path = plot_hybrid_roc_comparison(hybrid_comparison)
    matrix_path = plot_hybrid_confusion_grid(hybrid_comparison)
    print(methodology_path)
    print(hybrid_workflow_path)
    for path in accuracy_loss_paths:
        print(path)
    print(roc_path)
    print(matrix_path)


if __name__ == "__main__":
    main()

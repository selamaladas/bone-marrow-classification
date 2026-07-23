import shutil
from pathlib import Path

import pandas as pd


MODELS = [
    ("custom_cnn", "BM-CustomNet"),
    ("mobilenetv2", "MobileNetV2"),
    ("efficientnetb0", "EfficientNetB0"),
    ("efficientnetv2b0", "EfficientNetV2B0"),
    ("resnet50", "ResNet50"),
    ("resnet101", "ResNet101"),
    ("densenet121", "DenseNet121"),
    ("vgg16", "VGG16"),
    ("vgg19", "VGG19"),
    ("inceptionv3", "InceptionV3"),
    ("xception", "Xception"),
]

REQUIRED_SUFFIXES = [
    "_accuracy_loss.png",
    "_confusion_matrix.png",
    "_confusion_matrix.csv",
    "_roc_curves.png",
    "_class_auc.csv",
    "_classification_report.csv",
    "_metrics.csv",
    "_model_summary.csv",
]


def is_complete(model_dir: Path, model_name: str) -> bool:
    return all((model_dir / f"{model_name}{suffix}").exists() for suffix in REQUIRED_SUFFIXES)


def score_model_dir(model_dir: Path, model_name: str) -> float:
    metrics_path = model_dir / f"{model_name}_metrics.csv"
    try:
        metrics = pd.read_csv(metrics_path).iloc[0]
    except Exception:
        return -1.0
    return float(metrics.get("F1-score", metrics.get("Accuracy", -1.0)))


def find_best_complete(results_dir: Path, model_name: str) -> Path | None:
    candidates = [
        path
        for path in results_dir.glob(f"*/{model_name}")
        if path.is_dir() and is_complete(path, model_name)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: score_model_dir(path, model_name))


def copy_outputs(source_dir: Path, target_dir: Path, model_name: str) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for suffix in REQUIRED_SUFFIXES:
        source = source_dir / f"{model_name}{suffix}"
        if source.exists():
            shutil.copy2(source, target_dir / source.name)


def main() -> None:
    results_dir = Path("results")
    real_results_dir = results_dir / "REAL_TRAINING_RESULTS"
    package_dir = results_dir / "FINAL_PROJECT_RESULTS"
    package_dir.mkdir(parents=True, exist_ok=True)

    comparison_rows = []
    package_audit_rows = []

    for model_name, display_name in MODELS:
        best_dir = find_best_complete(real_results_dir, model_name)
        if best_dir is None:
            package_audit_rows.append(
                {
                    "Model": display_name,
                    "Status": "MISSING",
                    "Source": "",
                    "Reason": "No complete real-training run with all required files.",
                }
            )
            continue

        target_dir = package_dir / model_name
        copy_outputs(best_dir, target_dir, model_name)

        metrics = pd.read_csv(best_dir / f"{model_name}_metrics.csv").iloc[0].to_dict()
        metrics["Display Name"] = display_name
        metrics["Model Key"] = model_name
        metrics["Source Run"] = best_dir.parent.name
        comparison_rows.append(metrics)
        package_audit_rows.append(
            {
                "Model": display_name,
                "Status": "READY",
                "Source": str(best_dir),
                "Reason": "",
            }
        )

    if comparison_rows:
        comparison = pd.DataFrame(comparison_rows)
        columns = ["Display Name", "Model Key", "Precision", "Recall", "F1-score", "Accuracy", "AUC", "Source Run"]
        comparison = comparison[[column for column in columns if column in comparison.columns]]
        comparison.sort_values("F1-score", ascending=False).to_csv(
            package_dir / "final_model_comparison.csv",
            index=False,
        )

    pd.DataFrame(package_audit_rows).to_csv(package_dir / "final_package_audit.csv", index=False)
    print(package_dir)
    print(pd.DataFrame(package_audit_rows).to_string(index=False))


if __name__ == "__main__":
    main()

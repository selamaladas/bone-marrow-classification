from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd


PACKAGE_DIR = Path("results") / "FINAL_PROJECT_RESULTS"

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

MODEL_FILE_ALIASES = {
    "{key}_accuracy_loss.png": "accuracy_loss.png",
    "{key}_confusion_matrix.png": "confusion_matrix.png",
    "{key}_confusion_matrix.csv": "confusion_matrix.csv",
    "{key}_roc_curves.png": "roc_curve.png",
    "{key}_class_auc.csv": "class_auc.csv",
    "{key}_classification_report.csv": "classification_report.csv",
    "{key}_metrics.csv": "metrics.csv",
    "{key}_model_summary.csv": "model_summary.csv",
}

SECONDARY_ALIASES = {
    "ablation": [
        ("ablation_tests.csv", "ablation_tests.csv"),
    ],
    "cross_validation": [
        ("cross_validation_folds.csv", "cross_validation_folds.csv"),
        ("cross_validation_mean_std.csv", "cross_validation_mean_std.csv"),
    ],
    "optimization": [
        ("parameter_optimization_best_values.csv", "best_values.csv"),
        ("parameter_optimization_summary.csv", "optimization_summary.csv"),
    ],
}


def copy_if_exists(source: Path, target: Path) -> bool:
    if not source.exists():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return True


def build_model_comparison_alias() -> None:
    source = PACKAGE_DIR / "final_model_comparison.csv"
    target = PACKAGE_DIR / "model_comparison.csv"
    comparison = pd.read_csv(source)

    if "Model" not in comparison.columns:
        comparison.insert(0, "Model", comparison["Display Name"])

    columns = ["Model", "Accuracy", "Precision", "Recall", "F1-score", "AUC"]
    comparison[columns].to_csv(target, index=False)


def build_model_folders() -> list[dict[str, str]]:
    rows = []
    for key, display_name in MODELS:
        source_dir = PACKAGE_DIR / key
        target_dir = PACKAGE_DIR / display_name

        copied = 0
        missing = []
        for source_template, target_name in MODEL_FILE_ALIASES.items():
            source = source_dir / source_template.format(key=key)
            target = target_dir / target_name
            if copy_if_exists(source, target):
                copied += 1
            else:
                missing.append(source.name)

        rows.append(
            {
                "Model": display_name,
                "Folder": str(target_dir),
                "CopiedFiles": str(copied),
                "MissingFiles": "; ".join(missing),
            }
        )
    return rows


def build_secondary_folders() -> list[dict[str, str]]:
    rows = []
    source_dir = PACKAGE_DIR / "secondary_experiments"

    for folder_name, aliases in SECONDARY_ALIASES.items():
        target_dir = PACKAGE_DIR / folder_name
        for source_name, target_name in aliases:
            copied = copy_if_exists(source_dir / source_name, target_dir / target_name)
            rows.append(
                {
                    "Section": folder_name,
                    "File": target_name,
                    "Status": "READY" if copied else "MISSING",
                }
            )
    return rows


def main() -> None:
    if not (PACKAGE_DIR / "final_model_comparison.csv").exists():
        raise FileNotFoundError(PACKAGE_DIR / "final_model_comparison.csv")

    build_model_comparison_alias()
    model_rows = build_model_folders()
    secondary_rows = build_secondary_folders()

    pd.DataFrame(model_rows).to_csv(PACKAGE_DIR / "doctor_friendly_layout_audit.csv", index=False)
    pd.DataFrame(secondary_rows).to_csv(PACKAGE_DIR / "doctor_friendly_secondary_audit.csv", index=False)

    print(PACKAGE_DIR / "model_comparison.csv")
    print(pd.DataFrame(model_rows).to_string(index=False))
    print(pd.DataFrame(secondary_rows).to_string(index=False))


if __name__ == "__main__":
    main()

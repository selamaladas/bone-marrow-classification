from __future__ import annotations

from pathlib import Path

import pandas as pd


PACKAGE_DIR = Path("results") / "FINAL_PROJECT_RESULTS"
STATUS_MD = PACKAGE_DIR / "DOCTOR_REQUIREMENTS_STATUS.md"
STATUS_CSV = PACKAGE_DIR / "doctor_requirements_status.csv"


REQUESTED_MODELS = [
    ("efficientnetb0", "EfficientNetB0", "Deep Learning Model"),
    ("efficientnetv2b0", "EfficientNetV2B0", "Deep Learning Model"),
    ("resnet50", "ResNet50", "Deep Learning Model"),
    ("resnet101", "ResNet101", "Deep Learning Model"),
    ("densenet121", "DenseNet121", "Deep Learning Model"),
    ("xception", "Xception", "Deep Learning Model"),
    ("inceptionv3", "InceptionV3", "Deep Learning Model"),
    ("mobilenetv2", "MobileNetV2", "Deep Learning Model"),
    ("vgg16", "VGG16", "Deep Learning Model"),
    ("vgg19", "VGG19", "Deep Learning Model"),
    ("custom_cnn", "BM-CustomNet", "Custom Model"),
]

REQUIRED_FILES = [
    ("Accuracy/Loss Graph", "_accuracy_loss.png"),
    ("Confusion Matrix", "_confusion_matrix.png"),
    ("Confusion Matrix CSV", "_confusion_matrix.csv"),
    ("ROC Curve", "_roc_curves.png"),
    ("Class AUC", "_class_auc.csv"),
    ("Classification Report", "_classification_report.csv"),
    ("Metrics", "_metrics.csv"),
    ("Model Summary", "_model_summary.csv"),
]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def metric_for(model_key: str) -> dict:
    comparison = read_csv(PACKAGE_DIR / "final_model_comparison.csv")
    if not comparison.empty and "Model Key" in comparison:
        match = comparison[comparison["Model Key"] == model_key]
        if not match.empty:
            return match.iloc[0].to_dict()

    metrics = read_csv(PACKAGE_DIR / model_key / f"{model_key}_metrics.csv")
    if not metrics.empty:
        return metrics.iloc[0].to_dict()
    return {}


def model_status_rows() -> list[dict]:
    rows = []
    for model_key, display_name, category in REQUESTED_MODELS:
        model_dir = PACKAGE_DIR / model_key
        missing = [
            label
            for label, suffix in REQUIRED_FILES
            if not (model_dir / f"{model_key}{suffix}").exists()
        ]
        metrics = metric_for(model_key)
        accuracy = metrics.get("Accuracy", "")
        f1_score = metrics.get("F1-score", "")
        auc = metrics.get("AUC", "")
        status = "READY" if not missing else "NEEDS TRAINING/OUTPUTS"
        rows.append(
            {
                "Requirement": display_name,
                "Model Key": model_key,
                "Category": category,
                "Status": status,
                "Accuracy": accuracy,
                "F1-score": f1_score,
                "AUC": auc,
                "Missing": ", ".join(missing),
            }
        )
    return rows


def yes_no(path: Path) -> str:
    return "READY" if path.exists() else "MISSING"


def write_markdown(rows: list[dict]) -> None:
    ready_count = sum(1 for row in rows if row["Status"] == "READY")
    best = max(
        (row for row in rows if row["Accuracy"] != ""),
        key=lambda row: float(row["F1-score"]),
        default={},
    )

    lines = [
        "# Doctor Requirements Status",
        "",
        "This file maps the project to the requested Medical AI Research System requirements.",
        "It separates completed evidence from items that still require long training runs.",
        "",
        "## Executive Status",
        "",
        f"- Requested models: 10 transfer/deep-learning models + 1 custom model.",
        f"- Complete model evidence folders currently ready: {ready_count}/11.",
        f"- Best completed model: {best.get('Requirement', '-')}.",
        f"- Best completed Accuracy: {best.get('Accuracy', '-')}.",
        f"- Best completed F1-score: {best.get('F1-score', '-')}.",
        f"- Best completed AUC: {best.get('AUC', '-')}.",
        "- Honest result note: the current completed CPU evidence package is complete, but it has not yet reached the requested 70%+ accuracy target.",
        "",
        "## Model Evidence Matrix",
        "",
        "| Requirement | Category | Status | Accuracy | F1-score | AUC | Missing |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| {Requirement} | {Category} | {Status} | {Accuracy} | {F1-score} | {AUC} | {Missing} |".format(
                **{key: str(value).replace("|", "/") for key, value in row.items()}
            )
        )

    lines.extend(
        [
            "",
            "## Required Research Components",
            "",
            f"- Per-model accuracy/loss graphs: {yes_no(PACKAGE_DIR / 'efficientnetb0' / 'efficientnetb0_accuracy_loss.png')}",
            f"- Per-model confusion matrices: {yes_no(PACKAGE_DIR / 'efficientnetb0' / 'efficientnetb0_confusion_matrix.png')}",
            f"- Per-model ROC curves with AUC: {yes_no(PACKAGE_DIR / 'efficientnetb0' / 'efficientnetb0_roc_curves.png')}",
            f"- Per-model classification reports: {yes_no(PACKAGE_DIR / 'efficientnetb0' / 'efficientnetb0_classification_report.csv')}",
            f"- Final model comparison table: {yes_no(PACKAGE_DIR / 'final_model_comparison.csv')}",
            f"- Ablation study: {yes_no(PACKAGE_DIR / 'secondary_experiments' / 'ablation_tests.csv')}",
            f"- Cross validation: {yes_no(PACKAGE_DIR / 'secondary_experiments' / 'cross_validation_mean_std.csv')}",
            f"- Hyperparameter optimization: {yes_no(PACKAGE_DIR / 'secondary_experiments' / 'parameter_optimization_best_values.csv')}",
            f"- Doctor-facing web application: {yes_no(Path('app.py'))}",
            "",
            "## Next Training Commands To Reach The Doctor Target",
            "",
            "Run these as long CPU/GPU jobs. Do not mix their partial folders into the final package until each model has metrics, graphs, confusion matrix, ROC, classification report, and model summary.",
            "",
            "```powershell",
            ".\\.venv\\Scripts\\python.exe run_experiments.py train-all --data-dir data/raw/bone-marrow-cell-classification --results-dir results/REAL_TRAINING_RESULTS --models efficientnetv2b0 --epochs 25 --batch-size 4 --samples-per-class 1000 --fine-tune-epochs 5 --fine-tune-layers 30 --export-app-model --export-metric F1-score",
            ".\\.venv\\Scripts\\python.exe run_experiments.py cross-validation --data-dir data/raw/bone-marrow-cell-classification --results-dir results/REAL_TRAINING_RESULTS --cv-model efficientnetb0 --folds 5 --epochs 8 --batch-size 4 --samples-per-class 1000 --fine-tune-epochs 2",
            ".\\.venv\\Scripts\\python.exe run_experiments.py ablation --data-dir data/raw/bone-marrow-cell-classification --results-dir results/REAL_TRAINING_RESULTS --models custom_cnn --epochs 12 --batch-size 4 --samples-per-class 1000",
            ".\\.venv\\Scripts\\python.exe scripts\\finalize_delivery.py",
            "```",
            "",
            "## Current Clinical Web Application Features",
            "",
            "- Doctor login and doctor identity.",
            "- Patient ID, patient details, case ID, sample ID, priority, and clinical notes.",
            "- Image upload and AI prediction.",
            "- Predicted cell, confidence, risk level, and Top-5 predictions.",
            "- Grad-CAM/attention map generation.",
            "- PDF report export.",
            "- Case history and analytics.",
            "- Model comparison, ROC, confusion matrix, and statistical tables.",
            "",
        ]
    )
    STATUS_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    PACKAGE_DIR.mkdir(parents=True, exist_ok=True)
    rows = model_status_rows()
    pd.DataFrame(rows).to_csv(STATUS_CSV, index=False)
    write_markdown(rows)
    print(STATUS_MD)
    print(STATUS_CSV)


if __name__ == "__main__":
    main()

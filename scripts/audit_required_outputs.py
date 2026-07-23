from pathlib import Path

import pandas as pd


MODELS = [
    "custom_cnn",
    "mobilenetv2",
    "efficientnetb0",
    "efficientnetv2b0",
    "resnet50",
    "resnet101",
    "densenet121",
    "vgg16",
    "vgg19",
    "inceptionv3",
    "xception",
]

REQUIRED_SUFFIXES = {
    "Accuracy/Loss Graph": "_accuracy_loss.png",
    "Confusion Matrix PNG": "_confusion_matrix.png",
    "Confusion Matrix CSV": "_confusion_matrix.csv",
    "ROC Curve": "_roc_curves.png",
    "Class AUC": "_class_auc.csv",
    "Classification Report": "_classification_report.csv",
    "Metrics": "_metrics.csv",
    "Model Summary": "_model_summary.csv",
}


def has_required_files(model_dir: Path, model_name: str) -> bool:
    return all((model_dir / f"{model_name}{suffix}").exists() for suffix in REQUIRED_SUFFIXES.values())


def find_latest_complete_or_partial_model_dir(results_dir: Path, model_name: str) -> Path | None:
    candidates = sorted(
        results_dir.glob(f"*/*/{model_name}"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        candidates = sorted(
            (path for path in results_dir.glob(f"*/{model_name}") if path.is_dir()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
    complete_candidates = [path for path in candidates if has_required_files(path, model_name)]
    if complete_candidates:
        return complete_candidates[0]
    return candidates[0] if candidates else None


def audit(results_dir: Path) -> pd.DataFrame:
    rows = []
    for model_name in MODELS:
        model_dir = find_latest_complete_or_partial_model_dir(results_dir, model_name)
        row = {
            "Model": "BM-CustomNet" if model_name == "custom_cnn" else model_name,
            "Model Key": model_name,
            "Latest Folder": str(model_dir) if model_dir else "",
        }

        complete = True
        for label, suffix in REQUIRED_SUFFIXES.items():
            exists = bool(model_dir and (model_dir / f"{model_name}{suffix}").exists())
            row[label] = "OK" if exists else "MISSING"
            complete = complete and exists

        row["Complete"] = "YES" if complete else "NO"
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    results_dir = Path("results")
    output_dir = results_dir / "final_audit"
    output_dir.mkdir(parents=True, exist_ok=True)

    report = audit(results_dir)
    output_path = output_dir / "required_outputs_audit.csv"
    report.to_csv(output_path, index=False)
    print(output_path)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()

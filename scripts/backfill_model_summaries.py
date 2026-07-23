from pathlib import Path

import pandas as pd


def infer_actual_epochs(history_path: Path) -> int:
    if not history_path.exists():
        return 0
    try:
        return len(pd.read_csv(history_path))
    except Exception:
        return 0


def backfill_model_summary(model_dir: Path) -> Path | None:
    model_name = model_dir.name
    metrics_path = model_dir / f"{model_name}_metrics.csv"
    history_path = model_dir / f"{model_name}_history.csv"
    summary_path = model_dir / f"{model_name}_model_summary.csv"

    if summary_path.exists() or not metrics_path.exists():
        return None

    metrics = pd.read_csv(metrics_path).iloc[0].to_dict()
    summary = {
        "Model": metrics.get("Model", model_name),
        "Display Name": "BM-CustomNet" if model_name == "custom_cnn" else model_name,
        "Requested Epochs": "",
        "Actual Epochs": infer_actual_epochs(history_path),
        "Batch Size": "",
        "Samples per Class": "",
        "Learning Rate": "",
        "Optimizer": "",
        "Dropout": "",
        "Data Augmentation": "",
        "Batch Normalization": "",
        "ImageNet Weights": "",
        "Base Trainable": "",
        "Fine Tune Epochs": "",
        "Accuracy": metrics.get("Accuracy", ""),
        "Precision": metrics.get("Precision", ""),
        "Recall": metrics.get("Recall", ""),
        "F1-score": metrics.get("F1-score", ""),
        "AUC": metrics.get("AUC", ""),
    }
    pd.DataFrame([summary]).to_csv(summary_path, index=False)
    return summary_path


def main() -> None:
    created = []
    for metrics_path in Path("results").glob("*/*/*_metrics.csv"):
        summary_path = backfill_model_summary(metrics_path.parent)
        if summary_path:
            created.append(summary_path)

    if created:
        print("Created model summaries:")
        for path in created:
            print(path)
    else:
        print("No missing summaries needed backfill.")


if __name__ == "__main__":
    main()

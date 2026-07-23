import argparse
import shutil
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "REAL_TRAINING_RESULTS"
DEFAULT_APP_MODEL_PATH = PROJECT_ROOT / "models" / "bm_customnet.keras"


def resolve_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_candidates(results_dir: Path, metric_name: str) -> list[dict]:
    candidates = []
    for summary_path in results_dir.rglob("model_karsilastirma_ozeti.csv"):
        summary = pd.read_csv(summary_path)
        if metric_name not in summary.columns or "Model" not in summary.columns:
            continue

        for _, row in summary.iterrows():
            model_name = str(row["Model"])
            model_path = summary_path.parent / model_name / f"{model_name}.keras"
            if not model_path.exists():
                continue
            candidates.append(
                {
                    "model": model_name,
                    "display_name": str(row.get("Display Name", model_name)),
                    "metric": float(row[metric_name]),
                    "model_path": model_path,
                    "summary_path": summary_path,
                }
            )
    return candidates


def export_best_model(results_dir: Path, app_model_path: Path, metric_name: str) -> dict:
    candidates = load_candidates(results_dir, metric_name)
    if not candidates:
        raise SystemExit(f"No exportable model candidates found in {results_dir}")

    best = max(candidates, key=lambda item: item["metric"])
    app_model_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best["model_path"], app_model_path)
    return best


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export the best trained model to the app model path.")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--app-model-path", default=str(DEFAULT_APP_MODEL_PATH))
    parser.add_argument(
        "--metric",
        default="F1-score",
        choices=["Accuracy", "Precision", "Recall", "F1-score", "AUC"],
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    results_dir = resolve_path(args.results_dir)
    app_model_path = resolve_path(args.app_model_path)
    best = export_best_model(results_dir, app_model_path, args.metric)
    print(
        "App model exported: "
        f"{app_model_path} <- {best['model']} "
        f"({args.metric}={best['metric']:.4f})"
    )
    print(f"Source: {best['model_path']}")
    print(f"Summary: {best['summary_path']}")


if __name__ == "__main__":
    main()

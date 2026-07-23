import argparse
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> None:
    print("RUN:", " ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def latest_efficientnet_dir(results_dir: Path) -> Path | None:
    candidates = [
        path
        for path in results_dir.glob("*_model_karsilastirma/efficientnetb0")
        if (path / "efficientnetb0_metrics.csv").exists()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def copy_publication_figures(source_dir: Path) -> None:
    target = PROJECT_ROOT / "results" / "FINAL_PROJECT_RESULTS" / "PUBLICATION_FIGURES" / "efficientnetb0"
    target.mkdir(parents=True, exist_ok=True)
    for pattern in [
        "*accuracy_loss_clean.png",
        "*confusion_matrix_counts.png",
        "*confusion_matrix_normalized.png",
        "*roc_curve_clean.png",
        "*metrics.csv",
        "*classification_report.csv",
        "*class_auc.csv",
    ]:
        for source in source_dir.glob(pattern):
            shutil.copy2(source, target / source.name)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Finalize app model, reports, publication figures, and ZIP delivery.")
    parser.add_argument("--results-dir", default="results/REAL_TRAINING_RESULTS")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    results_dir = PROJECT_ROOT / args.results_dir

    run([sys.executable, "-u", "scripts/export_best_app_model.py"])
    run([sys.executable, "-u", "scripts/backfill_model_summaries.py"])
    run([sys.executable, "-u", "scripts/audit_required_outputs.py"])
    run([sys.executable, "-u", "scripts/build_final_results_package.py"])
    run([sys.executable, "-u", "scripts/generate_statistical_analysis.py"])
    run([sys.executable, "-u", "scripts/build_final_delivery_report.py"])
    run([sys.executable, "-u", "scripts/build_doctor_friendly_results_layout.py"])
    run([sys.executable, "-u", "scripts/build_doctor_evidence_index.py"])
    run([sys.executable, "-u", "scripts/build_doctor_requirements_status.py"])

    best_dir = latest_efficientnet_dir(results_dir)
    if best_dir is not None:
        copy_publication_figures(best_dir)

    package_dir = PROJECT_ROOT / "results" / "FINAL_PROJECT_RESULTS"
    zip_path = PROJECT_ROOT / "results" / "FINAL_PROJECT_RESULTS.zip"
    if zip_path.exists():
        zip_path.unlink()
    shutil.make_archive(str(zip_path.with_suffix("")), "zip", package_dir)
    print(f"ZIP: {zip_path}")


if __name__ == "__main__":
    main()

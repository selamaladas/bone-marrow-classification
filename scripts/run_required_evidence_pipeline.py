import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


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

PROJECT_ROOT = Path(__file__).resolve().parents[1]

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


def is_model_complete(results_dir: Path, model_name: str) -> bool:
    for model_dir in results_dir.glob(f"*/{model_name}"):
        if model_dir.is_dir() and all((model_dir / f"{model_name}{suffix}").exists() for suffix in REQUIRED_SUFFIXES):
            return True
    return False


def run_command(command: list[str], log_dir: Path, log_name: str, env: dict[str, str]) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    out_path = log_dir / f"{log_name}.out.log"
    err_path = log_dir / f"{log_name}.err.log"
    print("RUN:", " ".join(command), flush=True)
    print("OUT:", out_path, flush=True)
    print("ERR:", err_path, flush=True)
    with out_path.open("w", encoding="utf-8", errors="replace") as stdout, err_path.open(
        "w", encoding="utf-8", errors="replace"
    ) as stderr:
        process = subprocess.run(command, stdout=stdout, stderr=stderr, env=env, cwd=PROJECT_ROOT, check=False)
    if process.returncode != 0:
        raise RuntimeError(f"Command failed ({process.returncode}). Check {err_path}")


def make_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("TF_NUM_INTRAOP_THREADS", "2")
    env.setdefault("TF_NUM_INTEROP_THREADS", "2")
    return env


def train_missing_models(args, log_dir: Path, env: dict[str, str]) -> None:
    results_dir = Path(args.results_dir)
    failures = []
    for model_name in args.models:
        if args.skip_complete and is_model_complete(results_dir, model_name):
            print(f"SKIP complete model: {model_name}", flush=True)
            continue

        command = [
            sys.executable,
            "-u",
            "run_experiments.py",
            "train-all",
            "--data-dir",
            args.data_dir,
            "--results-dir",
            args.results_dir,
            "--models",
            model_name,
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--samples-per-class",
            str(args.samples_per_class),
            "--fine-tune-epochs",
            str(args.fine_tune_epochs),
            "--patience",
            str(args.patience),
        ]
        if args.no_imagenet_weights:
            command.append("--no-imagenet-weights")
        try:
            run_command(command, log_dir, f"train_{model_name}", env)
        except RuntimeError as exc:
            failures.append({"stage": f"train_{model_name}", "error": str(exc)})
            print(f"FAILED train_{model_name}: {exc}", flush=True)

    if failures:
        failure_path = log_dir / "model_training_failures.csv"
        import pandas as pd

        pd.DataFrame(failures).to_csv(failure_path, index=False)
        print(f"Failures recorded: {failure_path}", flush=True)


def run_secondary_experiments(args, log_dir: Path, env: dict[str, str]) -> None:
    if not args.run_secondary:
        return

    shared = [
        sys.executable,
        "-u",
        "run_experiments.py",
        "{command}",
        "--data-dir",
        args.data_dir,
        "--results-dir",
        args.results_dir,
        "--epochs",
        str(args.secondary_epochs),
        "--batch-size",
        str(args.batch_size),
        "--samples-per-class",
        str(args.secondary_samples_per_class),
        "--patience",
        str(args.patience),
    ]

    ablation = [item if item != "{command}" else "ablation" for item in shared]
    try:
        run_command(ablation, log_dir, "ablation_custom_cnn", env)
    except RuntimeError as exc:
        print(f"FAILED ablation_custom_cnn: {exc}", flush=True)

    cv = [item if item != "{command}" else "cross-validation" for item in shared]
    cv.extend(["--folds", str(args.folds), "--cv-model", args.cv_model])
    try:
        run_command(cv, log_dir, f"cross_validation_{args.cv_model}", env)
    except RuntimeError as exc:
        print(f"FAILED cross_validation_{args.cv_model}: {exc}", flush=True)

    optimize = [item if item != "{command}" else "optimize" for item in shared]
    optimize.extend(
        [
            "--optimization-model",
            args.optimization_model,
            "--learning-rates",
            args.learning_rates,
            "--batch-sizes",
            args.batch_sizes,
            "--optimizers",
            args.optimizers,
            "--dropouts",
            args.dropouts,
            "--optimization-samples-per-class",
            args.optimization_samples_per_class,
        ]
    )
    try:
        run_command(optimize, log_dir, f"optimization_{args.optimization_model}", env)
    except RuntimeError as exc:
        print(f"FAILED optimization_{args.optimization_model}: {exc}", flush=True)


def run_packaging(log_dir: Path, env: dict[str, str]) -> None:
    commands = [
        ([sys.executable, "-u", "scripts/export_best_app_model.py"], "export_best_app_model"),
        ([sys.executable, "-u", "scripts/backfill_model_summaries.py"], "backfill_model_summaries"),
        ([sys.executable, "-u", "scripts/audit_required_outputs.py"], "audit_required_outputs"),
        ([sys.executable, "-u", "scripts/build_final_results_package.py"], "build_final_results_package"),
        ([sys.executable, "-u", "scripts/generate_statistical_analysis.py"], "generate_statistical_analysis"),
    ]
    for command, name in commands:
        run_command(command, log_dir, name, env)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the evidence pipeline required for the final project.")
    parser.add_argument("--data-dir", default="data/raw/bone-marrow-cell-classification")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--secondary-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--samples-per-class", type=int, default=60)
    parser.add_argument("--secondary-samples-per-class", type=int, default=30)
    parser.add_argument("--fine-tune-epochs", type=int, default=0)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv-model", default="custom_cnn", choices=MODELS)
    parser.add_argument("--optimization-model", default="custom_cnn", choices=MODELS)
    parser.add_argument("--learning-rates", default="0.001,0.0001")
    parser.add_argument("--batch-sizes", default="4,8")
    parser.add_argument("--optimizers", default="adam,sgd")
    parser.add_argument("--dropouts", default="0.3,0.5")
    parser.add_argument("--optimization-samples-per-class", default="20,30")
    parser.add_argument("--no-skip-complete", dest="skip_complete", action="store_false")
    parser.add_argument("--no-secondary", dest="run_secondary", action="store_false")
    parser.add_argument("--no-imagenet-weights", action="store_true")
    parser.set_defaults(skip_complete=True, run_secondary=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    log_dir = Path(args.results_dir) / "final_evidence_logs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    env = make_env()
    train_missing_models(args, log_dir, env)
    run_secondary_experiments(args, log_dir, env)
    run_packaging(log_dir, env)
    print("Evidence pipeline completed.")
    print(f"Logs: {log_dir}")


if __name__ == "__main__":
    main()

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


def make_env() -> dict[str, str]:
    env = os.environ.copy()
    env["TF_ENABLE_ONEDNN_OPTS"] = "0"
    env["OMP_NUM_THREADS"] = "1"
    env["TF_NUM_INTRAOP_THREADS"] = "1"
    env["TF_NUM_INTEROP_THREADS"] = "1"
    return env


def run(command: list[str], stdout_path: Path, stderr_path: Path, env: dict[str, str]) -> None:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("w", encoding="utf-8", errors="replace") as stdout, stderr_path.open(
        "w", encoding="utf-8", errors="replace"
    ) as stderr:
        process = subprocess.run(command, stdout=stdout, stderr=stderr, env=env, cwd=PROJECT_ROOT, check=False)
    if process.returncode != 0:
        raise SystemExit(f"Command failed with code {process.returncode}. See {stderr_path}")


def write_settings(args, output_dir: Path) -> None:
    lines = [
        "# Real Training Run Settings",
        "",
        "These settings are intended for real, reproducible results.",
        "This folder must not mix old proof-only outputs.",
        "",
        f"- Data dir: `{args.data_dir}`",
        f"- Models: `{', '.join(args.models)}`",
        f"- Epochs: `{args.epochs}`",
        f"- Batch size: `{args.batch_size}`",
        f"- Samples per class cap: `{args.samples_per_class}`",
        f"- Image size: `{args.image_size}x{args.image_size}`",
        f"- Fine-tune epochs: `{args.fine_tune_epochs}`",
        f"- ImageNet weights: `{not args.no_imagenet_weights}`",
        f"- Class weights: `{not args.no_class_weights}`",
        f"- Batch normalization head: `{not args.no_batch_norm}`",
        f"- Seed: `{args.seed}`",
        "",
        "Important: `samples_per_class` is a cap, not synthetic balancing. Rare classes use all available images.",
    ]
    (output_dir / "REAL_TRAINING_SETTINGS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real model training into a clean results folder.")
    parser.add_argument("--data-dir", default="data/raw/bone-marrow-cell-classification")
    parser.add_argument("--output-dir", default="results/REAL_TRAINING_RESULTS")
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--samples-per-class", type=int, default=500)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--fine-tune-epochs", type=int, default=2)
    parser.add_argument("--fine-tune-layers", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-imagenet-weights", action="store_true")
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--no-batch-norm", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    log_dir = output_dir / "logs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_settings(args, output_dir)

    command = [
        sys.executable,
        "-u",
        "run_experiments.py",
        "train-all",
        "--data-dir",
        args.data_dir,
        "--results-dir",
        str(output_dir),
        "--models",
        *args.models,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--samples-per-class",
        str(args.samples_per_class),
        "--image-size",
        str(args.image_size),
        "--fine-tune-epochs",
        str(args.fine_tune_epochs),
        "--fine-tune-layers",
        str(args.fine_tune_layers),
        "--patience",
        str(args.patience),
        "--seed",
        str(args.seed),
        "--export-app-model",
        "--export-metric",
        "F1-score",
        "--app-model-path",
        str(PROJECT_ROOT / "models" / "bm_customnet.keras"),
    ]
    if args.no_imagenet_weights:
        command.append("--no-imagenet-weights")
    if args.no_class_weights:
        command.append("--no-class-weights")
    if args.no_batch_norm:
        command.append("--no-batch-norm")

    run(command, log_dir / "real_training.out.log", log_dir / "real_training.err.log", make_env())
    print(f"Real training completed: {output_dir}")


if __name__ == "__main__":
    main()

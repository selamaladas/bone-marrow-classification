import argparse
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_experiments import save_model_summary, save_summary, set_seed
from src.data_pipeline import discover_images, make_balanced_subset, split_dataset
from src.evaluation import save_classification_outputs, save_history_plot
from src.experiment_config import TRANSFER_MODEL_DISPLAY_NAMES
from src.model_factory import ApplicationPreprocessing


EPOCH_PATTERN = re.compile(
    r"loss:\s*([0-9.]+)\s*-\s*accuracy:\s*([0-9.]+)\s*-\s*"
    r"val_loss:\s*([0-9.]+)\s*-\s*val_accuracy:\s*([0-9.]+)"
)


def parse_completed_history(log_path: Path) -> dict[str, list[float]]:
    history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    if not log_path.exists():
        return history

    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = EPOCH_PATTERN.search(line)
        if not match:
            continue
        loss, accuracy, val_loss, val_accuracy = map(float, match.groups())
        history["loss"].append(loss)
        history["accuracy"].append(accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
    return history


def collect_predictions_low_memory(
    model,
    paths: list[str],
    labels,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    y_prob = []
    for path in paths:
        image = Image.open(path).convert("RGB").resize(image_size)
        array = np.asarray(image, dtype=np.float32) / 255.0
        batch = np.expand_dims(array, axis=0)
        probabilities = model(batch, training=False).numpy()[0]
        y_prob.append(probabilities)
    return np.asarray(labels, dtype=np.int32), np.asarray(y_prob, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved Keras checkpoint on the real test split.")
    parser.add_argument("--data-dir", default="data/raw/bone-marrow-cell-classification")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--log-path", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--results-dir", default="results/REAL_TRAINING_RESULTS")
    parser.add_argument("--requested-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--samples-per-class", type=int, default=500)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--optimizer", default="adam")
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--fine-tune-epochs", type=int, default=0)
    parser.add_argument("--no-batch-norm", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    history = parse_completed_history(Path(args.log_path))
    pd.DataFrame(history).to_csv(run_dir / f"{args.model_name}_history.csv", index=False)
    save_history_plot(history, run_dir, args.model_name)

    graphs_dir = Path(args.results_dir) / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_dir / f"{args.model_name}_accuracy_loss.png", graphs_dir / f"{args.model_name}_accuracy_loss.png")
    shutil.copy2(run_dir / f"{args.model_name}_history.csv", graphs_dir / f"{args.model_name}_history.csv")

    paths, labels = discover_images(args.data_dir)
    paths, labels = make_balanced_subset(paths, labels, args.samples_per_class, args.seed)
    splits = split_dataset(paths, labels, seed=args.seed)
    test_paths, test_labels = splits["test"]

    model = load_model(
        args.checkpoint,
        custom_objects={"ApplicationPreprocessing": ApplicationPreprocessing},
        compile=False,
    )
    image_size = (args.image_size, args.image_size)
    y_true, y_prob = collect_predictions_low_memory(model, test_paths, test_labels, image_size)
    metrics = save_classification_outputs(y_true, y_prob, run_dir, args.model_name)
    metrics["Display Name"] = TRANSFER_MODEL_DISPLAY_NAMES.get(args.model_name, args.model_name)

    summary_args = SimpleNamespace(
        epochs=args.requested_epochs,
        batch_size=args.batch_size,
        samples_per_class=args.samples_per_class,
        image_size=args.image_size,
        imagenet_weights=True,
        train_base=False,
        fine_tune_epochs=args.fine_tune_epochs,
    )
    save_model_summary(
        run_dir=run_dir,
        model_name=args.model_name,
        display_name=metrics["Display Name"],
        args=summary_args,
        history=history,
        metrics=metrics,
        use_augmentation=True,
        use_batch_norm=not args.no_batch_norm,
        use_dropout=True,
        dropout_rate=args.dropout,
        learning_rate=args.learning_rate,
        optimizer_name=args.optimizer,
    )
    save_summary([metrics], run_dir.parent / "model_karsilastirma_ozeti.csv")
    print(f"Recovered checkpoint evaluation complete: {run_dir}")


if __name__ == "__main__":
    main()

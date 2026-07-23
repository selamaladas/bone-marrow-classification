import argparse
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import ImageFile
from sklearn.utils.class_weight import compute_class_weight

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

from tensorflow.keras.callbacks import Callback, ReduceLROnPlateau
from tensorflow.keras.models import load_model

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_experiments import enable_fine_tuning, save_model_summary, save_summary, set_seed
from scripts.evaluate_saved_checkpoint import parse_completed_history
from src.data_pipeline import discover_images, make_balanced_subset, make_tf_dataset, split_dataset
from src.evaluation import collect_predictions, save_classification_outputs, save_history_plot
from src.experiment_config import TRANSFER_MODEL_DISPLAY_NAMES
from src.model_factory import ApplicationPreprocessing, make_optimizer


ImageFile.LOAD_TRUNCATED_IMAGES = True


class SaveIfBetter(Callback):
    def __init__(self, checkpoint_path: Path, initial_best: float):
        super().__init__()
        self.checkpoint_path = checkpoint_path
        self.best = initial_best

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current = logs.get("val_loss")
        if current is None:
            return
        if float(current) < self.best:
            self.best = float(current)
            self.model.save(self.checkpoint_path)
            print(
                f"Saved improved checkpoint: {self.checkpoint_path} "
                f"(val_loss={self.best:.4f})",
                flush=True,
            )


def append_history(history: dict[str, list[float]], new_history: dict[str, list[float]]) -> dict[str, list[float]]:
    combined = {key: list(values) for key, values in history.items()}
    for key, values in new_history.items():
        if key not in {"loss", "accuracy", "val_loss", "val_accuracy"}:
            continue
        combined.setdefault(key, []).extend(float(value) for value in values)
    return combined


def core_history(history: dict[str, list[float]]) -> dict[str, list[float]]:
    return {
        key: list(history.get(key, []))
        for key in ["loss", "accuracy", "val_loss", "val_accuracy"]
    }


def write_status(
    run_dir: Path,
    history: dict[str, list[float]],
    base_added: int,
    fine_tune_added: int,
    model_name: str,
) -> None:
    best_val_accuracy = max(history.get("val_accuracy", [0.0]))
    best_val_loss = min(history.get("val_loss", [0.0]))
    lines = [
        f"# {model_name} Doctor Run Resume Status",
        "",
        f"- Completed epochs in history: {len(history.get('loss', []))}",
        f"- Base epochs added by resume: {base_added}",
        f"- Fine-tune epochs added by resume: {fine_tune_added}",
        f"- Best validation accuracy: {best_val_accuracy:.4f}",
        f"- Best validation loss: {best_val_loss:.4f}",
        f"- Final model file: {model_name}.keras",
        "- Final outputs regenerated: metrics, classification report, confusion matrix, ROC curves, history plots.",
        "",
    ]
    (run_dir / "DOCTOR_RESUME_STATUS.md").write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Resume a transfer-learning doctor run from a saved checkpoint.")
    parser.add_argument("--data-dir", default="data/raw/bone-marrow-cell-classification")
    parser.add_argument("--results-dir", default="results/REAL_TRAINING_RESULTS")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--log-path", required=True)
    parser.add_argument(
        "--completed-extra-log",
        action="append",
        default=[],
        help="Additional logs with completed epoch summaries to include in recovery resumes.",
    )
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--base-epochs", type=int, default=25)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--fine-tune-layers", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--samples-per-class", type=int, default=1000)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-5)
    parser.add_argument("--optimizer", default="adam", choices=["adam", "sgd"])
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--no-batch-norm", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    set_seed(args.seed)
    run_dir = Path(args.run_dir)
    checkpoint_path = Path(args.checkpoint)
    run_dir.mkdir(parents=True, exist_ok=True)

    history = parse_completed_history(Path(args.log_path))
    for extra_log in args.completed_extra_log:
        history = append_history(history, parse_completed_history(Path(extra_log)))
    history = core_history(history)
    completed_epochs = len(history.get("loss", []))
    completed_base_epochs = min(completed_epochs, args.base_epochs)
    completed_fine_tune_epochs = max(0, completed_epochs - args.base_epochs)
    base_remaining = max(0, args.base_epochs - completed_base_epochs)
    fine_tune_remaining = max(0, args.fine_tune_epochs - completed_fine_tune_epochs)
    print(
        "Resume plan: "
        f"completed={completed_epochs}, "
        f"base_remaining={base_remaining}, "
        f"fine_tune_remaining={fine_tune_remaining}",
        flush=True,
    )

    paths, labels = discover_images(args.data_dir)
    paths, labels = make_balanced_subset(paths, labels, args.samples_per_class, args.seed)
    splits = split_dataset(paths, labels, seed=args.seed)
    train_paths, train_labels = splits["train"]
    val_paths, val_labels = splits["validation"]
    test_paths, test_labels = splits["test"]
    image_size = (args.image_size, args.image_size)

    train_ds = make_tf_dataset(
        train_paths,
        train_labels,
        batch_size=args.batch_size,
        shuffle=True,
        augment=True,
        seed=args.seed,
        image_size=image_size,
    )
    val_ds = make_tf_dataset(
        val_paths,
        val_labels,
        batch_size=args.batch_size,
        shuffle=False,
        augment=False,
        seed=args.seed,
        image_size=image_size,
    )

    class_weight = None
    if not args.no_class_weights:
        present_classes = np.unique(train_labels)
        weights = compute_class_weight(class_weight="balanced", classes=present_classes, y=train_labels)
        class_weight = {int(class_index): float(weight) for class_index, weight in zip(present_classes, weights)}

    model = load_model(
        checkpoint_path,
        custom_objects={"ApplicationPreprocessing": ApplicationPreprocessing},
        compile=False,
    )
    callbacks = [
        SaveIfBetter(checkpoint_path, min(history.get("val_loss", [float("inf")]))),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
    ]

    base_added = 0
    if base_remaining > 0:
        model.compile(
            optimizer=make_optimizer(args.optimizer, args.learning_rate),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        base_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=base_remaining,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=1,
        )
        base_added = len(base_history.history.get("loss", []))
        history = append_history(history, base_history.history)

    fine_tune_added = 0
    if args.model_name != "custom_cnn" and fine_tune_remaining > 0:
        enable_fine_tuning(model, args.fine_tune_layers)
        model.compile(
            optimizer=make_optimizer(args.optimizer, args.fine_tune_learning_rate),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        fine_tune_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_remaining,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=1,
        )
        fine_tune_added = len(fine_tune_history.history.get("loss", []))
        history = append_history(history, fine_tune_history.history)

    output_history = core_history(history)
    pd.DataFrame(output_history).to_csv(run_dir / f"{args.model_name}_history.csv", index=False)
    save_history_plot(output_history, run_dir, args.model_name)

    graphs_dir = Path(args.results_dir) / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_dir / f"{args.model_name}_accuracy_loss.png", graphs_dir / f"{args.model_name}_accuracy_loss.png")
    shutil.copy2(run_dir / f"{args.model_name}_history.csv", graphs_dir / f"{args.model_name}_history.csv")

    best_model = load_model(
        checkpoint_path,
        custom_objects={"ApplicationPreprocessing": ApplicationPreprocessing},
        compile=False,
    )
    test_ds = make_tf_dataset(
        test_paths,
        test_labels,
        batch_size=args.batch_size,
        shuffle=False,
        augment=False,
        seed=args.seed,
        image_size=image_size,
    )
    y_true, y_prob = collect_predictions(best_model, test_ds)
    metrics = save_classification_outputs(y_true, y_prob, run_dir, args.model_name)
    metrics["Display Name"] = TRANSFER_MODEL_DISPLAY_NAMES.get(args.model_name, args.model_name)

    summary_args = SimpleNamespace(
        epochs=args.base_epochs,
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
        history=output_history,
        metrics=metrics,
        use_augmentation=True,
        use_batch_norm=not args.no_batch_norm,
        use_dropout=True,
        dropout_rate=args.dropout,
        learning_rate=args.learning_rate,
        optimizer_name=args.optimizer,
    )
    save_summary([metrics], run_dir.parent / "model_karsilastirma_ozeti.csv")
    write_status(run_dir, output_history, base_added, fine_tune_added, args.model_name)
    print(f"Transfer doctor run resumed and completed: {run_dir}", flush=True)


if __name__ == "__main__":
    main()

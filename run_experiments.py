import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiment_config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_RESULTS_DIR,
    MODEL_NAMES,
    TRANSFER_MODEL_DISPLAY_NAMES,
)

DEFAULT_DATA_DIR = "data/raw/bone-marrow-cell-classification"
PROJECT_ROOT = Path(__file__).resolve().parent


def project_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def set_seed(seed: int) -> None:
    import tensorflow as tf

    np.random.seed(seed)
    tf.random.set_seed(seed)


def prepare_paths(args):
    from src.data_pipeline import discover_images, make_balanced_subset

    paths, labels = discover_images(args.data_dir)
    paths, labels = make_balanced_subset(paths, labels, args.samples_per_class, args.seed)
    return paths, labels


def train_and_evaluate(
    model_name: str,
    train_data,
    validation_data,
    test_data,
    output_dir: Path,
    args,
    use_augmentation: bool = True,
    use_batch_norm: bool = True,
    use_dropout: bool = True,
    dropout_rate: float | None = None,
    learning_rate: float | None = None,
    optimizer_name: str | None = None,
) -> dict:
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from tensorflow.keras.models import load_model
    from sklearn.utils.class_weight import compute_class_weight

    from src.data_pipeline import make_tf_dataset
    from src.evaluation import collect_predictions, save_classification_outputs, save_history_plot
    from src.model_factory import build_model, make_optimizer

    display_name = TRANSFER_MODEL_DISPLAY_NAMES.get(model_name, model_name)
    run_dir = output_dir / model_name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = run_dir / f"{model_name}.keras"

    train_paths, train_labels = train_data
    val_paths, val_labels = validation_data
    test_paths, test_labels = test_data
    image_size = (args.image_size, args.image_size)
    input_shape = (args.image_size, args.image_size, 3)

    train_ds = make_tf_dataset(
        train_paths,
        train_labels,
        batch_size=args.batch_size,
        shuffle=True,
        augment=use_augmentation,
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
    test_ds = make_tf_dataset(
        test_paths,
        test_labels,
        batch_size=args.batch_size,
        shuffle=False,
        augment=False,
        seed=args.seed,
        image_size=image_size,
    )

    model = build_model(
        model_name=model_name,
        learning_rate=learning_rate or args.learning_rate,
        optimizer_name=optimizer_name or args.optimizer,
        dropout_rate=dropout_rate if dropout_rate is not None else args.dropout,
        train_base=args.train_base,
        imagenet_weights=args.imagenet_weights,
        use_batch_norm=use_batch_norm,
        use_dropout=use_dropout,
        input_shape=input_shape,
    )

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True),
        ModelCheckpoint(str(best_model_path), monitor="val_loss", save_best_only=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
    ]
    class_weight = None
    if args.class_weights:
        present_classes = np.unique(train_labels)
        weights = compute_class_weight(class_weight="balanced", classes=present_classes, y=train_labels)
        class_weight = {int(class_index): float(weight) for class_index, weight in zip(present_classes, weights)}

    combined_history = {}
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=1,
    )
    append_history(combined_history, history.history)

    if model_name != "custom_cnn" and args.fine_tune_epochs > 0:
        enable_fine_tuning(model, args.fine_tune_layers)
        model.compile(
            optimizer=make_optimizer(optimizer_name or args.optimizer, args.fine_tune_learning_rate),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        fine_tune_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=1,
        )
        append_history(combined_history, fine_tune_history.history)

    pd.DataFrame(combined_history).to_csv(run_dir / f"{model_name}_history.csv", index=False)
    save_history_plot(combined_history, run_dir, model_name)
    graphs_dir = project_path(args.results_dir) / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_dir / f"{model_name}_accuracy_loss.png", graphs_dir / f"{model_name}_accuracy_loss.png")
    shutil.copy2(run_dir / f"{model_name}_history.csv", graphs_dir / f"{model_name}_history.csv")

    if best_model_path.exists():
        model = load_model(best_model_path)

    y_true, y_prob = collect_predictions(model, test_ds)
    metrics = save_classification_outputs(y_true, y_prob, run_dir, model_name)
    metrics["Display Name"] = display_name
    save_model_summary(
        run_dir=run_dir,
        model_name=model_name,
        display_name=display_name,
        args=args,
        history=combined_history,
        metrics=metrics,
        use_augmentation=use_augmentation,
        use_batch_norm=use_batch_norm,
        use_dropout=use_dropout,
        dropout_rate=dropout_rate if dropout_rate is not None else args.dropout,
        learning_rate=learning_rate or args.learning_rate,
        optimizer_name=optimizer_name or args.optimizer,
    )
    return metrics


def command_train_all(args) -> None:
    from src.data_pipeline import split_dataset

    set_seed(args.seed)
    paths, labels = prepare_paths(args)
    splits = split_dataset(paths, labels, seed=args.seed)

    output_dir = make_output_dir(args, "model_karsilastirma")
    all_metrics = []
    for model_name in args.models:
        print(f"\n=== {model_name} egitimi basliyor ===")
        metrics = train_and_evaluate(
            model_name,
            splits["train"],
            splits["validation"],
            splits["test"],
            output_dir,
            args,
            use_batch_norm=args.batch_norm,
        )
        all_metrics.append(metrics)

    save_summary(all_metrics, output_dir / "model_karsilastirma_ozeti.csv")
    if args.export_app_model:
        export_app_model(all_metrics, output_dir, args)


def append_history(combined_history: dict, new_history: dict) -> None:
    for key, values in new_history.items():
        combined_history.setdefault(key, []).extend(values)


def enable_fine_tuning(model, trainable_layers: int) -> None:
    base_model = next(
        (
            layer
            for layer in model.layers
            if hasattr(layer, "layers") and len(getattr(layer, "layers", [])) > 20
        ),
        None,
    )
    if base_model is None:
        return

    base_model.trainable = True
    frozen_until = max(0, len(base_model.layers) - trainable_layers)
    for layer in base_model.layers[:frozen_until]:
        layer.trainable = False
    for layer in base_model.layers[frozen_until:]:
        layer.trainable = True


def save_model_summary(
    run_dir: Path,
    model_name: str,
    display_name: str,
    args,
    history: dict,
    metrics: dict,
    use_augmentation: bool,
    use_batch_norm: bool,
    use_dropout: bool,
    dropout_rate: float,
    learning_rate: float,
    optimizer_name: str,
) -> None:
    summary = {
        "Model": model_name,
        "Display Name": display_name,
        "Requested Epochs": args.epochs,
        "Actual Epochs": len(history.get("loss", [])),
        "Batch Size": args.batch_size,
        "Samples per Class": args.samples_per_class if args.samples_per_class is not None else "all",
        "Image Size": f"{args.image_size}x{args.image_size}",
        "Learning Rate": learning_rate,
        "Optimizer": optimizer_name,
        "Dropout": dropout_rate if use_dropout else 0.0,
        "Data Augmentation": use_augmentation,
        "Batch Normalization": use_batch_norm,
        "ImageNet Weights": args.imagenet_weights and model_name != "custom_cnn",
        "Base Trainable": args.train_base if model_name != "custom_cnn" else "not_applicable",
        "Fine Tune Epochs": args.fine_tune_epochs if model_name != "custom_cnn" else 0,
        "Accuracy": metrics.get("Accuracy"),
        "Precision": metrics.get("Precision"),
        "Recall": metrics.get("Recall"),
        "F1-score": metrics.get("F1-score"),
        "AUC": metrics.get("AUC"),
    }
    pd.DataFrame([summary]).to_csv(run_dir / f"{model_name}_model_summary.csv", index=False)


def command_cross_validation(args) -> None:
    from sklearn.model_selection import StratifiedKFold, train_test_split

    set_seed(args.seed)
    paths, labels = prepare_paths(args)
    output_dir = make_output_dir(args, "cross_validation")
    fold_metrics = []
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    for fold_index, (train_indices, test_indices) in enumerate(splitter.split(paths, labels), start=1):
        fold_dir = output_dir / f"fold_{fold_index}"
        train_paths = [paths[index] for index in train_indices]
        train_labels = labels[train_indices]
        test_paths = [paths[index] for index in test_indices]
        test_labels = labels[test_indices]

        stratify_labels = train_labels
        unique_labels, label_counts = np.unique(train_labels, return_counts=True)
        if len(unique_labels) < 2 or int(label_counts.min()) < 2:
            stratify_labels = None

        try:
            fold_train_paths, fold_val_paths, fold_train_labels, fold_val_labels = train_test_split(
                train_paths,
                train_labels,
                test_size=0.15,
                random_state=args.seed,
                stratify=stratify_labels,
            )
        except ValueError:
            fold_train_paths, fold_val_paths, fold_train_labels, fold_val_labels = train_test_split(
                train_paths,
                train_labels,
                test_size=0.15,
                random_state=args.seed,
                stratify=None,
            )

        metrics = train_and_evaluate(
            args.cv_model,
            (fold_train_paths, fold_train_labels),
            (fold_val_paths, fold_val_labels),
            (test_paths, test_labels),
            fold_dir,
            args,
        )
        metrics["Fold"] = fold_index
        fold_metrics.append(metrics)

    summary = pd.DataFrame(fold_metrics)
    summary.to_csv(output_dir / "cross_validation_folds.csv", index=False)
    numeric_columns = ["Accuracy", "Precision", "Recall", "F1-score", "AUC"]
    stats = summary[numeric_columns].agg(["mean", "std"]).reset_index().rename(columns={"index": "Statistic"})
    stats.to_csv(output_dir / "cross_validation_mean_std.csv", index=False)


def command_optimize(args) -> None:
    from src.data_pipeline import split_dataset

    set_seed(args.seed)
    output_dir = make_output_dir(args, "parametre_optimizasyonu")
    results = []

    learning_rates = [float(value) for value in args.learning_rates.split(",")]
    batch_sizes = [int(value) for value in args.batch_sizes.split(",")]
    optimizers = [value.strip() for value in args.optimizers.split(",")]
    dropouts = [float(value) for value in args.dropouts.split(",")]
    sample_sizes = [int(value) for value in args.optimization_samples_per_class.split(",")]

    original_batch_size = args.batch_size
    original_samples_per_class = args.samples_per_class
    for samples_per_class in sample_sizes:
        args.samples_per_class = samples_per_class
        paths, labels = prepare_paths(args)
        splits = split_dataset(paths, labels, seed=args.seed)
        for learning_rate in learning_rates:
            for batch_size in batch_sizes:
                for optimizer_name in optimizers:
                    for dropout in dropouts:
                        args.batch_size = batch_size
                        run_name = (
                            f"samples_{samples_per_class}_lr_{learning_rate}_"
                            f"bs_{batch_size}_{optimizer_name}_dropout_{dropout}"
                        )
                        metrics = train_and_evaluate(
                            args.optimization_model,
                            splits["train"],
                            splits["validation"],
                            splits["test"],
                            output_dir / run_name,
                            args,
                            dropout_rate=dropout,
                            learning_rate=learning_rate,
                            optimizer_name=optimizer_name,
                        )
                        metrics.update(
                            {
                                "Learning Rate": learning_rate,
                                "Batch Size": batch_size,
                                "Optimizer": optimizer_name,
                                "Dropout": dropout,
                                "Samples per Class": samples_per_class,
                            }
                        )
                        results.append(metrics)

    args.batch_size = original_batch_size
    args.samples_per_class = original_samples_per_class
    save_summary(results, output_dir / "parametre_optimizasyonu_ozeti.csv")
    save_optimization_best_values(results, output_dir / "parametre_optimizasyonu_en_iyi_degerler.csv")


def save_optimization_best_values(rows: list[dict], path: Path) -> None:
    if not rows:
        return

    best_row = max(rows, key=lambda row: float(row["Accuracy"]))

    def tried_values(column: str) -> str:
        values = list(dict.fromkeys(str(row[column]) for row in rows))
        return ", ".join(values)

    table = [
        {
            "Parameter": "Learning Rate",
            "Tried Values": tried_values("Learning Rate"),
            "Best Value": best_row["Learning Rate"],
        },
        {
            "Parameter": "Batch Size",
            "Tried Values": tried_values("Batch Size"),
            "Best Value": best_row["Batch Size"],
        },
        {
            "Parameter": "Optimizer",
            "Tried Values": tried_values("Optimizer"),
            "Best Value": best_row["Optimizer"],
        },
        {
            "Parameter": "Dropout",
            "Tried Values": tried_values("Dropout"),
            "Best Value": best_row["Dropout"],
        },
        {
            "Parameter": "Samples per Class",
            "Tried Values": tried_values("Samples per Class"),
            "Best Value": best_row["Samples per Class"],
        },
    ]
    pd.DataFrame(table).to_csv(path, index=False)


def command_ablation(args) -> None:
    from src.data_pipeline import split_dataset

    set_seed(args.seed)
    paths, labels = prepare_paths(args)
    splits = split_dataset(paths, labels, seed=args.seed)
    output_dir = make_output_dir(args, "ablasyon_testleri")

    experiments = [
        ("Without Augmentation", False, True, True),
        ("With Augmentation", True, True, True),
        ("Without Dropout", True, True, False),
        ("With Dropout", True, True, True),
        ("Without BatchNorm", True, False, True),
        ("With BatchNorm", True, True, True),
    ]
    results = []
    for experiment_name, use_aug, use_bn, use_do in experiments:
        metrics = train_and_evaluate(
            "custom_cnn",
            splits["train"],
            splits["validation"],
            splits["test"],
            output_dir / experiment_name,
            args,
            use_augmentation=use_aug,
            use_batch_norm=use_bn,
            use_dropout=use_do,
        )
        metrics["Ablation"] = experiment_name
        results.append(metrics)

    save_summary(results, output_dir / "ablasyon_testleri_ozeti.csv")


def command_full(args) -> None:
    command_train_all(args)
    command_ablation(args)
    command_optimize(args)
    command_cross_validation(args)


def make_output_dir(args, name: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = project_path(args.results_dir) / f"{timestamp}_{name}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def save_summary(rows: list[dict], path: Path) -> None:
    summary = pd.DataFrame(rows)
    metric_columns = [column for column in ["Accuracy", "Precision", "Recall", "F1-score", "AUC"] if column in summary]
    if metric_columns:
        summary = summary.sort_values(metric_columns[0], ascending=False)
    summary.to_csv(path, index=False)
    print(f"Ozet kaydedildi: {path}")


def export_app_model(rows: list[dict], output_dir: Path, args) -> None:
    if not rows:
        return

    metric_name = args.export_metric
    if metric_name not in rows[0]:
        raise ValueError(f"Uygulama modeli secimi icin metrik bulunamadi: {metric_name}")

    best_row = max(rows, key=lambda row: float(row[metric_name]))
    model_name = best_row["Model"]
    source_path = output_dir / model_name / f"{model_name}.keras"
    if not source_path.exists():
        raise FileNotFoundError(f"En iyi model dosyasi bulunamadi: {source_path}")

    app_model_path = project_path(args.app_model_path)
    app_model_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, app_model_path)
    print(
        "Uygulama modeli guncellendi: "
        f"{app_model_path} <- {model_name} ({metric_name}={float(best_row[metric_name]):.4f})"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kemik iligi hucre siniflandirma deneyleri")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command in ["train-all", "cross-validation", "optimize", "ablation", "full"]:
        add_common_arguments(subparsers.add_parser(command))

    return parser


def normalize_legacy_args(argv: list[str]) -> list[str]:
    commands = {"train-all", "cross-validation", "optimize", "ablation", "full"}
    if not argv or argv[0] in commands or "--model" not in argv:
        return argv

    normalized = ["train-all"]
    if "--data-dir" not in argv:
        normalized.extend(["--data-dir", DEFAULT_DATA_DIR])

    index = 0
    while index < len(argv):
        value = argv[index]
        if value == "--model":
            if index + 1 >= len(argv):
                raise SystemExit("--model icin model adi gerekli.")
            normalized.extend(["--models", argv[index + 1]])
            index += 2
            continue
        normalized.append(value)
        index += 1

    return normalized


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", required=True, help="Sinif klasorlerini iceren veri seti yolu")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--fine-tune-epochs", type=int, default=0)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-5)
    parser.add_argument("--fine-tune-layers", type=int, default=30)
    parser.add_argument("--optimizer", default="adam", choices=["adam", "sgd"])
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--samples-per-class", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--class-weights", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-norm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--train-base", action="store_true")
    parser.add_argument(
        "--imagenet-weights",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Transfer learning modellerinde ImageNet agirliklarini kullanir.",
    )
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cv-model", default="custom_cnn", choices=MODEL_NAMES)
    parser.add_argument("--optimization-model", default="custom_cnn", choices=MODEL_NAMES)
    parser.add_argument("--learning-rates", default="0.001,0.0001")
    parser.add_argument("--batch-sizes", default="16,32,64")
    parser.add_argument("--optimizers", default="adam,sgd")
    parser.add_argument("--dropouts", default="0.3,0.5")
    parser.add_argument("--optimization-samples-per-class", default="100,300,500")
    parser.add_argument("--export-app-model", action="store_true")
    parser.add_argument("--app-model-name", default="custom_cnn", choices=MODEL_NAMES)
    parser.add_argument("--app-model-path", default="models/bm_customnet.keras")
    parser.add_argument(
        "--export-metric",
        default="Accuracy",
        choices=["Accuracy", "Precision", "Recall", "F1-score", "AUC"],
        help="train-all sonunda uygulamaya aktarilacak en iyi modeli secerken kullanilacak metrik",
    )


if __name__ == "__main__":
    parsed_args = build_parser().parse_args(normalize_legacy_args(sys.argv[1:]))
    if parsed_args.command == "train-all":
        command_train_all(parsed_args)
    elif parsed_args.command == "cross-validation":
        command_cross_validation(parsed_args)
    elif parsed_args.command == "optimize":
        command_optimize(parsed_args)
    elif parsed_args.command == "ablation":
        command_ablation(parsed_args)
    elif parsed_args.command == "full":
        command_full(parsed_args)

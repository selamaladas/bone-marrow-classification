import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_experiments import set_seed
from src.classes import CLASS_NAMES
from src.data_pipeline import discover_images, make_balanced_subset, make_tf_dataset, split_dataset
from src.evaluation import save_classification_outputs
from src.model_factory import ApplicationPreprocessing


CLASSIFIERS = {
    "svm": lambda seed: SVC(C=3.0, kernel="rbf", probability=True, class_weight="balanced", random_state=seed),
    "random_forest": lambda seed: RandomForestClassifier(
        n_estimators=250,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    ),
    "adaboost": lambda seed: AdaBoostClassifier(n_estimators=180, learning_rate=0.6, random_state=seed),
    "knn": lambda seed: KNeighborsClassifier(n_neighbors=5, weights="distance"),
    "mlp": lambda seed: MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        alpha=1e-4,
        learning_rate_init=1e-3,
        max_iter=250,
        early_stopping=True,
        random_state=seed,
    ),
    "naive_bayes": lambda seed: GaussianNB(),
}


DISPLAY_NAMES = {
    "svm": "EfficientNetB0 + SVM",
    "random_forest": "EfficientNetB0 + Random Forest",
    "adaboost": "EfficientNetB0 + AdaBoost",
    "knn": "EfficientNetB0 + kNN",
    "mlp": "EfficientNetB0 + MLP",
    "naive_bayes": "EfficientNetB0 + Naive Bayes",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CNN feature extractor + classical ML hybrid experiments."
    )
    parser.add_argument("--data-dir", default="data/raw/bone-marrow-cell-classification")
    parser.add_argument(
        "--checkpoint",
        default=(
            "results/REAL_TRAINING_RESULTS/"
            "20260527_125930_model_karsilastirma/efficientnetb0/efficientnetb0.keras"
        ),
    )
    parser.add_argument("--results-dir", default="results/FINAL_PROJECT_RESULTS/hybrid_ai")
    parser.add_argument("--samples-per-class", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pca-components", type=int, default=256)
    parser.add_argument(
        "--feature-layer",
        default="dropout",
        help="Layer name or index used as the CNN feature vector.",
    )
    parser.add_argument(
        "--classifiers",
        nargs="+",
        default=["svm", "random_forest", "adaboost", "knn", "mlp", "naive_bayes"],
        choices=sorted(CLASSIFIERS),
    )
    parser.add_argument(
        "--svm-c-values",
        default="3.0",
        help="Comma-separated C values used when svm is selected.",
    )
    parser.add_argument(
        "--svm-gamma-values",
        default="scale",
        help="Comma-separated gamma values used when svm is selected.",
    )
    return parser


def make_feature_extractor(checkpoint: Path, feature_layer_selector: str):
    from tensorflow.keras.models import Model, load_model

    model = load_model(
        checkpoint,
        custom_objects={"ApplicationPreprocessing": ApplicationPreprocessing},
        compile=False,
    )
    if len(model.layers) < 2:
        raise ValueError("Checkpoint does not contain enough layers for feature extraction.")

    if feature_layer_selector.lstrip("-").isdigit():
        feature_layer = model.layers[int(feature_layer_selector)]
    else:
        feature_layer = model.get_layer(feature_layer_selector)
    return Model(inputs=model.input, outputs=feature_layer.output), feature_layer.name


def extract_features(feature_extractor, paths, labels, args) -> tuple[np.ndarray, np.ndarray]:
    dataset = make_tf_dataset(
        paths,
        labels,
        batch_size=args.batch_size,
        shuffle=False,
        augment=False,
        seed=args.seed,
        image_size=(args.image_size, args.image_size),
    )
    feature_batches = []
    label_batches = []
    for images, encoded_labels in dataset:
        features = feature_extractor.predict(images, verbose=0)
        feature_batches.append(features.reshape(features.shape[0], -1))
        label_batches.append(np.argmax(encoded_labels.numpy(), axis=1))
    return np.concatenate(feature_batches), np.concatenate(label_batches)


def align_probabilities(classifier, probabilities: np.ndarray) -> np.ndarray:
    aligned = np.zeros((probabilities.shape[0], len(CLASS_NAMES)), dtype=float)
    for source_index, class_index in enumerate(classifier.classes_):
        aligned[:, int(class_index)] = probabilities[:, source_index]
    row_sums = aligned.sum(axis=1, keepdims=True)
    return np.divide(aligned, row_sums, out=aligned, where=row_sums != 0)


def save_feature_summary(output_dir: Path, feature_layer: str, train_shape, test_shape, args) -> None:
    summary = pd.DataFrame(
        [
            {"Item": "CNN backbone", "Value": "EfficientNetB0"},
            {"Item": "Feature layer", "Value": feature_layer},
            {"Item": "Train feature matrix", "Value": f"{train_shape[0]} x {train_shape[1]}"},
            {"Item": "Test feature matrix", "Value": f"{test_shape[0]} x {test_shape[1]}"},
            {"Item": "PCA components", "Value": args.pca_components},
            {"Item": "Samples per class cap", "Value": args.samples_per_class},
            {"Item": "Image size", "Value": f"{args.image_size}x{args.image_size}"},
        ]
    )
    summary.to_csv(output_dir / "hybrid_feature_extraction_summary.csv", index=False)


def plot_hybrid_comparison(summary: pd.DataFrame, output_dir: Path) -> None:
    ordered = summary.sort_values("Accuracy", ascending=False)
    plt.figure(figsize=(11, 6))
    plt.barh(ordered["Display Name"], ordered["Accuracy"] * 100, color="#2f80ed")
    plt.xlabel("Accuracy (%)")
    plt.title("Hybrid AI Model Comparison")
    plt.xlim(0, 100)
    plt.gca().invert_yaxis()
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "hybrid_model_comparison.png", dpi=300)
    plt.close()


def parse_float_or_string_values(raw_values: str) -> list[float | str]:
    values: list[float | str] = []
    for raw_value in raw_values.split(","):
        value = raw_value.strip()
        if not value:
            continue
        try:
            values.append(float(value))
        except ValueError:
            values.append(value)
    return values


def classifier_jobs(args) -> list[tuple[str, str, object]]:
    jobs = []
    for classifier_name in args.classifiers:
        if classifier_name != "svm":
            jobs.append((classifier_name, DISPLAY_NAMES[classifier_name], CLASSIFIERS[classifier_name](args.seed)))
            continue

        c_values = parse_float_or_string_values(args.svm_c_values)
        gamma_values = parse_float_or_string_values(args.svm_gamma_values)
        for c_value in c_values:
            for gamma_value in gamma_values:
                suffix = f"c{str(c_value).replace('.', 'p')}_g{str(gamma_value).replace('.', 'p')}"
                model_name = f"svm_{suffix}"
                display_name = f"EfficientNetB0 + SVM (C={c_value}, gamma={gamma_value})"
                estimator = SVC(
                    C=float(c_value),
                    kernel="rbf",
                    gamma=gamma_value,
                    probability=True,
                    class_weight="balanced",
                    random_state=args.seed,
                )
                jobs.append((model_name, display_name, estimator))
    return jobs


def main() -> None:
    args = build_parser().parse_args()
    set_seed(args.seed)

    output_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths, labels = discover_images(args.data_dir)
    paths, labels = make_balanced_subset(paths, labels, args.samples_per_class, args.seed)
    splits = split_dataset(paths, labels, seed=args.seed)

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    feature_extractor, feature_layer = make_feature_extractor(checkpoint, args.feature_layer)
    train_paths, train_labels = splits["train"]
    test_paths, test_labels = splits["test"]
    x_train, y_train = extract_features(feature_extractor, train_paths, train_labels, args)
    x_test, y_test = extract_features(feature_extractor, test_paths, test_labels, args)
    save_feature_summary(output_dir, feature_layer, x_train.shape, x_test.shape, args)

    pca_components = min(args.pca_components, x_train.shape[0] - 1, x_train.shape[1])
    results = []
    for classifier_name, display_name, estimator in classifier_jobs(args):
        model_name = f"efficientnetb0_{classifier_name}"
        run_dir = output_dir / model_name
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"Training hybrid classifier: {display_name}", flush=True)

        steps = [("scaler", StandardScaler())]
        if pca_components > 0:
            steps.append(("pca", PCA(n_components=pca_components, random_state=args.seed)))
        steps.append(("classifier", estimator))
        pipeline = Pipeline(steps)
        pipeline.fit(x_train, y_train)

        classifier = pipeline.named_steps["classifier"]
        if hasattr(pipeline, "predict_proba"):
            y_prob_raw = pipeline.predict_proba(x_test)
            y_prob = align_probabilities(classifier, y_prob_raw)
        else:
            y_pred = pipeline.predict(x_test)
            y_prob = np.eye(len(CLASS_NAMES))[y_pred]

        metrics = save_classification_outputs(y_test, y_prob, run_dir, model_name)
        metrics["Display Name"] = display_name
        metrics["CNN Backbone"] = "EfficientNetB0"
        metrics["ML Classifier"] = classifier_name
        metrics["Feature Layer"] = feature_layer
        metrics["PCA Components"] = pca_components
        pd.DataFrame([metrics]).to_csv(run_dir / f"{model_name}_hybrid_summary.csv", index=False)
        results.append(metrics)

    summary = pd.DataFrame(results).sort_values("Accuracy", ascending=False)
    summary.to_csv(output_dir / "hybrid_model_comparison.csv", index=False)
    plot_hybrid_comparison(summary, output_dir)
    print(f"Hybrid AI experiments completed: {output_dir}", flush=True)


if __name__ == "__main__":
    main()

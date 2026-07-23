from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from src.classes import CLASS_NAMES

MODEL_PATH = Path("models/bm_customnet.keras")
IMAGE_SIZE = (224, 224)


@dataclass(frozen=True)
class Prediction:
    label: str
    probability: float


@dataclass(frozen=True)
class PredictionResult:
    top_predictions: list[Prediction]
    demo_mode: bool


def preprocess_image(image: Image.Image) -> np.ndarray:
    resized = image.convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)


def top_k_predictions(probabilities: Iterable[float], k: int = 3) -> list[Prediction]:
    probs = np.asarray(list(probabilities), dtype=np.float32)
    top_indices = np.argsort(probs)[::-1][:k]
    return [
        Prediction(label=CLASS_NAMES[index], probability=float(probs[index]))
        for index in top_indices
    ]


def _demo_probabilities(image: Image.Image) -> np.ndarray:
    array = np.asarray(image.convert("RGB").resize((32, 32)), dtype=np.float32)
    channel_means = array.mean(axis=(0, 1))
    seed = int(channel_means.dot(np.array([17, 31, 43])) + array.std())
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=len(CLASS_NAMES))
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


@lru_cache(maxsize=1)
def _load_model():
    from tensorflow.keras.models import load_model

    from src.model_factory import ApplicationPreprocessing

    return load_model(
        MODEL_PATH,
        custom_objects={"ApplicationPreprocessing": ApplicationPreprocessing},
    )


def load_prediction_model():
    return _load_model()


def predict_image(image: Image.Image, top_k: int = 3) -> PredictionResult:
    if MODEL_PATH.exists():
        model = _load_model()
        batch = preprocess_image(image)
        probabilities = model.predict(batch, verbose=0)[0]
        return PredictionResult(
            top_predictions=top_k_predictions(probabilities, k=top_k),
            demo_mode=False,
        )

    probabilities = _demo_probabilities(image)
    return PredictionResult(
        top_predictions=top_k_predictions(probabilities, k=top_k),
        demo_mode=True,
    )


def find_transfer_base_model(model):
    for layer in model.layers:
        if hasattr(layer, "layers") and len(getattr(layer, "layers", [])) > 20:
            return layer
    return None


def find_last_conv_layer(model):
    for layer in reversed(model.layers):
        if layer.__class__.__name__ == "Conv2D":
            return layer
    return None


def make_gradcam_overlay(image: Image.Image, class_index: int | None = None, alpha: float = 0.45) -> Image.Image:
    import tensorflow as tf
    from tensorflow.keras.models import Model

    model = _load_model()
    base_model = find_transfer_base_model(model)
    if base_model is None:
        raise ValueError("Grad-CAM icin transfer model tabani bulunamadi.")

    last_conv_layer = find_last_conv_layer(base_model)
    if last_conv_layer is None:
        raise ValueError("Grad-CAM icin Conv2D katmani bulunamadi.")

    batch = tf.convert_to_tensor(preprocess_image(image))
    base_index = model.layers.index(base_model)

    x = batch
    for layer in model.layers[1:base_index]:
        x = layer(x, training=False)

    conv_model = Model(base_model.input, [last_conv_layer.output, base_model.output])
    with tf.GradientTape() as tape:
        conv_outputs, base_outputs = conv_model(x, training=False)
        predictions = base_outputs
        for layer in model.layers[base_index + 1 :]:
            predictions = layer(predictions, training=False)

        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        class_score = predictions[:, class_index]

    gradients = tape.gradient(class_score, conv_outputs)
    pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_gradients, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    max_value = tf.reduce_max(heatmap)
    heatmap = tf.where(max_value > 0, heatmap / max_value, heatmap)
    heatmap_array = heatmap.numpy()

    heatmap_image = Image.fromarray(np.uint8(255 * heatmap_array)).resize(IMAGE_SIZE)
    heatmap_array = np.asarray(heatmap_image, dtype=np.float32) / 255.0

    try:
        import matplotlib.cm as cm

        colored = cm.get_cmap("jet")(heatmap_array)[..., :3]
    except Exception:
        colored = np.stack([heatmap_array, np.zeros_like(heatmap_array), 1.0 - heatmap_array], axis=-1)

    original = image.convert("RGB").resize(IMAGE_SIZE)
    original_array = np.asarray(original, dtype=np.float32) / 255.0
    overlay = np.clip((1.0 - alpha) * original_array + alpha * colored, 0.0, 1.0)
    return Image.fromarray(np.uint8(overlay * 255))

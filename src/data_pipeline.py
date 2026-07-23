from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from src.classes import CLASS_NAMES
from src.experiment_config import IMAGE_SIZE

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def discover_images(data_dir: str | Path) -> tuple[list[str], np.ndarray]:
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Veri seti klasoru bulunamadi: {data_path}")

    paths: list[str] = []
    labels: list[int] = []
    class_to_index = {name: index for index, name in enumerate(CLASS_NAMES)}

    for file_path in data_path.rglob("*"):
        if not file_path.is_file() or file_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label_name = next(
            (part for part in file_path.parts if part in class_to_index),
            None,
        )
        if label_name is None:
            continue

        paths.append(str(file_path))
        labels.append(class_to_index[label_name])

    if not paths:
        raise ValueError(
            "Goruntu bulunamadi. Beklenen yapi: data/kemik_iligi/ABE/*.jpg gibi "
            "21 sinif klasoru iceren bir veri seti klasoru."
        )

    return paths, np.asarray(labels, dtype=np.int32)


def make_balanced_subset(
    paths: list[str],
    labels: np.ndarray,
    samples_per_class: int | None,
    seed: int,
) -> tuple[list[str], np.ndarray]:
    if samples_per_class is None:
        return paths, labels

    rng = np.random.default_rng(seed)
    selected_indices: list[int] = []
    labels_array = np.asarray(labels)

    for class_index in range(len(CLASS_NAMES)):
        class_indices = np.where(labels_array == class_index)[0]
        if len(class_indices) == 0:
            continue
        take_count = min(samples_per_class, len(class_indices))
        selected_indices.extend(rng.choice(class_indices, size=take_count, replace=False))

    selected_indices = sorted(selected_indices)
    return [paths[index] for index in selected_indices], labels_array[selected_indices]


def split_dataset(
    paths: list[str],
    labels: np.ndarray,
    seed: int = 42,
    train_size: float = 0.70,
    validation_size: float = 0.15,
) -> dict[str, tuple[list[str], np.ndarray]]:
    test_size = 1.0 - train_size - validation_size
    if test_size <= 0:
        raise ValueError("Train, validation ve test oranlari toplamda 1.0 olmalidir.")

    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths,
        labels,
        test_size=(1.0 - train_size),
        random_state=seed,
        stratify=labels,
    )

    validation_ratio_in_temp = validation_size / (validation_size + test_size)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=(1.0 - validation_ratio_in_temp),
        random_state=seed,
        stratify=temp_labels,
    )

    return {
        "train": (train_paths, train_labels),
        "validation": (val_paths, val_labels),
        "test": (test_paths, test_labels),
    }


def _load_image(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    return _load_image_with_size(path, label, IMAGE_SIZE)


def _load_image_with_size(
    path: tf.Tensor,
    label: tf.Tensor,
    image_size: tuple[int, int],
) -> tuple[tf.Tensor, tf.Tensor]:
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.resize(image, image_size)
    image = tf.cast(image, tf.float32) / 255.0
    label = tf.one_hot(label, depth=len(CLASS_NAMES))
    return image, label


def _augment_image(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    rotations = tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32)
    image = tf.image.rot90(image, k=rotations)
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, max_delta=0.08)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label


def make_tf_dataset(
    paths: list[str],
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
    augment: bool,
    seed: int = 42,
    image_size: tuple[int, int] = IMAGE_SIZE,
    num_parallel_calls: int = 1,
    prefetch_buffer: int = 1,
) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True)
    dataset = dataset.map(
        lambda path, label: _load_image_with_size(path, label, image_size),
        num_parallel_calls=num_parallel_calls,
    )
    if augment:
        dataset = dataset.map(_augment_image, num_parallel_calls=num_parallel_calls)
    return dataset.batch(batch_size).prefetch(prefetch_buffer)

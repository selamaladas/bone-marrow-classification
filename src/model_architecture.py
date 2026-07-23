from tensorflow.keras import layers, models, regularizers

from src.classes import CLASS_NAMES


def build_bm_customnet(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    dropout_rate: float = 0.5,
    use_batch_norm: bool = True,
    use_dropout: bool = True,
):
    l2 = regularizers.l2(1e-4)

    def maybe_batch_norm():
        return layers.BatchNormalization() if use_batch_norm else layers.Activation("linear")

    def maybe_dropout(rate: float):
        return layers.Dropout(rate) if use_dropout else layers.Activation("linear")

    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(16, (3, 3), strides=2, activation="relu", padding="same", kernel_regularizer=l2),
            maybe_batch_norm(),
            layers.MaxPooling2D((2, 2)),
            maybe_dropout(0.25),
            layers.Conv2D(32, (3, 3), strides=2, activation="relu", padding="same", kernel_regularizer=l2),
            maybe_batch_norm(),
            layers.MaxPooling2D((2, 2)),
            maybe_dropout(0.25),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same", kernel_regularizer=l2),
            maybe_batch_norm(),
            layers.MaxPooling2D((2, 2)),
            maybe_dropout(0.3),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same", kernel_regularizer=l2),
            maybe_batch_norm(),
            layers.MaxPooling2D((2, 2)),
            maybe_dropout(0.35),
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation="relu", kernel_regularizer=l2),
            maybe_batch_norm(),
            maybe_dropout(dropout_rate),
            layers.Dense(len(CLASS_NAMES), activation="softmax"),
        ],
        name="BM-CustomNet",
    )
    return model

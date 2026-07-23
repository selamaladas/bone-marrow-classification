import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import (
    DenseNet121,
    EfficientNetB0,
    EfficientNetV2B0,
    InceptionV3,
    MobileNetV2,
    ResNet50,
    ResNet101,
    VGG16,
    VGG19,
    Xception,
)

from src.classes import CLASS_NAMES
from src.experiment_config import INPUT_SHAPE
from src.model_architecture import build_bm_customnet


@tf.keras.utils.register_keras_serializable(package="BoneMarrow")
class ApplicationPreprocessing(layers.Layer):
    """Serializable ImageNet preprocessing for applications without built-in layers."""

    def __init__(self, mode: str, **kwargs):
        super().__init__(**kwargs)
        self.mode = mode

    def call(self, inputs):
        x = tf.cast(inputs, tf.float32)
        if self.mode == "caffe":
            x = x * 255.0
            x = tf.reverse(x, axis=[-1])
            mean = tf.constant([103.939, 116.779, 123.68], dtype=tf.float32)
            return x - mean
        if self.mode == "torch":
            return (x * 255.0 / 127.5) - 1.0
        if self.mode == "tf":
            return (x * 2.0) - 1.0
        if self.mode == "efficientnet":
            return x * 255.0
        return x

    def get_config(self):
        config = super().get_config()
        config.update({"mode": self.mode})
        return config


def make_optimizer(name: str, learning_rate: float):
    normalized = name.lower()
    if normalized == "adam":
        return optimizers.Adam(learning_rate=learning_rate)
    if normalized == "sgd":
        return optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
    raise ValueError(f"Desteklenmeyen optimizer: {name}")


def build_model(
    model_name: str,
    learning_rate: float,
    optimizer_name: str = "adam",
    dropout_rate: float = 0.5,
    train_base: bool = False,
    imagenet_weights: bool = False,
    use_batch_norm: bool = True,
    use_dropout: bool = True,
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
):
    normalized = model_name.lower()

    if normalized == "custom_cnn":
        model = build_bm_customnet(
            input_shape=input_shape,
            dropout_rate=dropout_rate,
            use_batch_norm=use_batch_norm,
            use_dropout=use_dropout,
        )
    else:
        model = build_transfer_model(
            normalized,
            dropout_rate=dropout_rate,
            train_base=train_base,
            imagenet_weights=imagenet_weights,
            use_batch_norm=use_batch_norm,
            use_dropout=use_dropout,
            input_shape=input_shape,
        )

    model.compile(
        optimizer=make_optimizer(optimizer_name, learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_transfer_model(
    model_name: str,
    dropout_rate: float,
    train_base: bool,
    imagenet_weights: bool,
    use_batch_norm: bool = True,
    use_dropout: bool = True,
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
):
    constructors = {
        "vgg16": VGG16,
        "vgg19": VGG19,
        "resnet50": ResNet50,
        "resnet101": ResNet101,
        "densenet121": DenseNet121,
        "mobilenetv2": MobileNetV2,
        "efficientnetb0": EfficientNetB0,
        "efficientnetv2b0": EfficientNetV2B0,
        "inceptionv3": InceptionV3,
        "xception": Xception,
    }
    if model_name not in constructors:
        raise ValueError(f"Desteklenmeyen model: {model_name}")

    weights = "imagenet" if imagenet_weights else None
    base_model = constructors[model_name](
        include_top=False,
        weights=weights,
        input_shape=input_shape,
    )
    base_model.trainable = train_base

    inputs = layers.Input(shape=input_shape)
    x = inputs
    if imagenet_weights:
        if model_name in {"vgg16", "vgg19", "resnet50", "resnet101"}:
            x = ApplicationPreprocessing("caffe", name=f"{model_name}_preprocess")(x)
        elif model_name == "densenet121":
            x = ApplicationPreprocessing("torch", name=f"{model_name}_preprocess")(x)
        elif model_name in {"mobilenetv2", "inceptionv3", "xception"}:
            x = ApplicationPreprocessing("tf", name=f"{model_name}_preprocess")(x)
        elif model_name in {"efficientnetb0", "efficientnetv2b0"}:
            x = ApplicationPreprocessing("efficientnet", name=f"{model_name}_preprocess")(x)

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    if use_batch_norm:
        x = layers.BatchNormalization()(x)
    if use_dropout:
        x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    return models.Model(inputs, outputs, name=model_name)

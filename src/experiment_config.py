from pathlib import Path

IMAGE_SIZE = (224, 224)
INPUT_SHAPE = (224, 224, 3)
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 20
DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_RESULTS_DIR = Path("results")

MODEL_NAMES = [
    "custom_cnn",
    "vgg16",
    "vgg19",
    "resnet50",
    "resnet101",
    "densenet121",
    "mobilenetv2",
    "efficientnetb0",
    "efficientnetv2b0",
    "inceptionv3",
    "xception",
]

TRANSFER_MODEL_DISPLAY_NAMES = {
    "custom_cnn": "BM-CustomNet",
    "vgg16": "VGG16",
    "vgg19": "VGG19",
    "resnet50": "ResNet50",
    "resnet101": "ResNet101",
    "densenet121": "DenseNet121",
    "mobilenetv2": "MobileNetV2",
    "efficientnetb0": "EfficientNetB0",
    "efficientnetv2b0": "EfficientNetV2B0",
    "inceptionv3": "InceptionV3",
    "xception": "Xception",
}

from __future__ import annotations

import tensorflow as tf


def build_transfer_model(
    input_shape: tuple[int, int, int],
    num_classes: int,
    base_name: str = "MobileNetV2",
    dropout_rate: float = 0.3,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    inputs = tf.keras.Input(shape=input_shape)

    if base_name == "MobileNetV2":
        # Data pipeline normalizes images to [0, 1]. Scale back to [0, 255]
        # before applying the MobileNetV2 preprocessing to avoid near-constant input.
        x = tf.keras.layers.Rescaling(255.0)(inputs)
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
        base_model = tf.keras.applications.MobileNetV2(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
        )
    elif base_name == "ResNet50":
        # ResNet50 preprocessing expects [0, 255] inputs as well.
        x = tf.keras.layers.Rescaling(255.0)(inputs)
        x = tf.keras.applications.resnet50.preprocess_input(x)
        base_model = tf.keras.applications.ResNet50(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
        )
    else:
        raise ValueError("base_name must be MobileNetV2 or ResNet50")

    base_model.trainable = False
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="urdu_transfer")
    return model, base_model


def unfreeze_from(base_model: tf.keras.Model, fine_tune_at: int) -> None:
    base_model.trainable = True
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

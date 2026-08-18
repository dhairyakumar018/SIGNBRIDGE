"""
SignBridge AI — Keras Model Architectures

Builds BiLSTM and GRU neural networks for temporal sign sequence classification.
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from typing import Dict, Any


def build_bilstm_model(
    sequence_length: int = 30,
    total_features: int = 225,
    num_classes: int = 10,
    lstm_units_1: int = 128,
    lstm_units_2: int = 64,
    dense_units: int = 128,
    dropout_rate: float = 0.3,
    learning_rate: float = 0.001,
) -> tf.keras.Model:
    """
    Builds baseline BiLSTM architecture specified in master prompt.
    """
    inputs = layers.Input(shape=(sequence_length, total_features), name="landmark_sequence")

    x = layers.BatchNormalization(name="input_bn")(inputs)

    # Layer 1: Bidirectional LSTM
    x = layers.Bidirectional(
        layers.LSTM(lstm_units_1, return_sequences=True), name="bilstm_layer_1"
    )(x)
    x = layers.Dropout(dropout_rate, name="dropout_1")(x)

    # Layer 2: LSTM
    x = layers.LSTM(lstm_units_2, return_sequences=False, name="lstm_layer_2")(x)
    x = layers.Dropout(dropout_rate, name="dropout_2")(x)

    # Layer 3: Dense
    x = layers.Dense(dense_units, activation="relu", name="dense_1")(x)
    x = layers.BatchNormalization(name="bn_dense")(x)
    x = layers.Dropout(dropout_rate, name="dropout_dense")(x)

    # Output Layer
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="ISL-BiLSTM-v1")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def build_gru_model(
    sequence_length: int = 30,
    total_features: int = 225,
    num_classes: int = 10,
    gru_units_1: int = 128,
    gru_units_2: int = 64,
    dense_units: int = 128,
    dropout_rate: float = 0.3,
    learning_rate: float = 0.001,
) -> tf.keras.Model:
    """Builds alternative GRU model architecture."""
    inputs = layers.Input(shape=(sequence_length, total_features), name="landmark_sequence")
    x = layers.BatchNormalization()(inputs)

    x = layers.GRU(gru_units_1, return_sequences=True)(x)
    x = layers.Dropout(dropout_rate)(x)

    x = layers.GRU(gru_units_2, return_sequences=False)(x)
    x = layers.Dropout(dropout_rate)(x)

    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="ISL-GRU-v1")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_model(config: Dict[str, Any], num_classes: int) -> tf.keras.Model:
    """Factory method to instantiate model by type from config."""
    mtype = config.get("model_type", "bilstm").lower()
    seq_len = config.get("sequence_length", 30)
    feats = config.get("total_features", 225)
    lr = config.get("learning_rate", 0.001)

    if mtype == "gru":
        return build_gru_model(
            sequence_length=seq_len,
            total_features=feats,
            num_classes=num_classes,
            learning_rate=lr,
        )
    else:
        return build_bilstm_model(
            sequence_length=seq_len,
            total_features=feats,
            num_classes=num_classes,
            learning_rate=lr,
        )

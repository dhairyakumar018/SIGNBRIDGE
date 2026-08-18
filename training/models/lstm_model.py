"""
SignBridge AI — BiLSTM Model Builder

Builds configurable BiLSTM models for temporal sign recognition.
Designed for easy replacement with GRU, Transformer, or other architectures.
"""

import tensorflow as tf
from tensorflow.keras import layers, models


def build_bilstm(
    sequence_length: int,
    num_features: int,
    num_classes: int,
    lstm_units: int = 128,
    num_lstm_layers: int = 2,
    dropout_rate: float = 0.3,
    dense_units: int = 64,
    bidirectional: bool = True,
) -> tf.keras.Model:
    """
    Build a BiLSTM model for sequence classification.

    Args:
        sequence_length: Number of frames in each sequence
        num_features: Number of features per frame (landmark vector size)
        num_classes: Number of sign classes
        lstm_units: Units per LSTM layer
        num_lstm_layers: Number of stacked LSTM layers
        dropout_rate: Dropout rate
        dense_units: Dense layer units before output
        bidirectional: Whether to use bidirectional LSTM

    Returns:
        Compiled Keras model
    """
    inputs = layers.Input(shape=(sequence_length, num_features), name="landmark_sequence")

    x = inputs

    # Batch normalization on input
    x = layers.BatchNormalization()(x)

    # Stacked LSTM layers
    for i in range(num_lstm_layers):
        return_sequences = i < num_lstm_layers - 1  # Only last layer returns final output
        lstm_layer = layers.LSTM(
            lstm_units,
            return_sequences=return_sequences,
            name=f"lstm_{i+1}",
        )
        if bidirectional:
            x = layers.Bidirectional(lstm_layer, name=f"bilstm_{i+1}")(x)
        else:
            x = lstm_layer(x)

        x = layers.Dropout(dropout_rate, name=f"dropout_{i+1}")(x)

    # Dense classification head
    x = layers.Dense(dense_units, activation="relu", name="dense_1")(x)
    x = layers.BatchNormalization(name="bn_dense")(x)
    x = layers.Dropout(dropout_rate, name="dropout_dense")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="ISL-LSTM")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def build_gru(
    sequence_length: int,
    num_features: int,
    num_classes: int,
    gru_units: int = 128,
    num_gru_layers: int = 2,
    dropout_rate: float = 0.3,
    dense_units: int = 64,
) -> tf.keras.Model:
    """Build a GRU model as an alternative to BiLSTM."""
    inputs = layers.Input(shape=(sequence_length, num_features))
    x = layers.BatchNormalization()(inputs)

    for i in range(num_gru_layers):
        return_sequences = i < num_gru_layers - 1
        x = layers.GRU(gru_units, return_sequences=return_sequences)(x)
        x = layers.Dropout(dropout_rate)(x)

    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="ISL-GRU")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# Model registry for easy swapping
MODEL_REGISTRY = {
    "bilstm": build_bilstm,
    "gru": build_gru,
}


def get_model(model_type: str = "bilstm", **kwargs) -> tf.keras.Model:
    """Get a model by name from the registry."""
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model type: {model_type}. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[model_type](**kwargs)

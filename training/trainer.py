"""
SignBridge AI — Model Trainer

Handles Keras model training, callbacks (Early Stopping, Model Checkpoint, LR Reduction),
resume support, best model selection, and training history logging.
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple

import tensorflow as tf

from training.model import get_model
from training.utils import setup_logger

logger = setup_logger("trainer")


class ModelTrainer:
    """Trains sequence recognition models with callbacks and checkpointing."""

    def __init__(self, config: Dict[str, Any], models_dir: str = "models"):
        self.config = config
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.epochs = self.config.get("epochs", 100)
        self.batch_size = self.config.get("batch_size", 32)
        self.early_stopping_patience = self.config.get("early_stopping_patience", 12)
        self.reduce_lr_patience = self.config.get("reduce_lr_patience", 5)

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        num_classes: int,
        resume: bool = False,
    ) -> Tuple[tf.keras.Model, Dict[str, Any]]:
        """
        Trains model with validation and callbacks.

        Returns:
            (best_model, training_history_dict)
        """
        best_model_path = self.models_dir / "best_model.keras"
        checkpoint_path = self.models_dir / "checkpoint.keras"

        model = None
        initial_epoch = 0

        # Resume training from checkpoint if requested
        if resume and checkpoint_path.exists():
            try:
                model = tf.keras.models.load_model(str(checkpoint_path))
                logger.info(f"Resuming training from checkpoint: {checkpoint_path}")
            except Exception as e:
                logger.warning(f"Could not load checkpoint: {e}. Building new model.")

        if model is None:
            model = get_model(self.config, num_classes=num_classes)

        model.summary()

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=self.early_stopping_patience,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=self.reduce_lr_patience,
                min_lr=1e-6,
                verbose=1,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(best_model_path),
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                save_best_only=False,
                verbose=0,
            ),
        ]

        print("\n" + "=" * 50)
        print("  STARTING AUTOMATED MODEL TRAINING")
        print("=" * 50)

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=self.epochs,
            batch_size=self.batch_size,
            initial_epoch=initial_epoch,
            callbacks=callbacks,
            verbose=1,
        )

        # Always reload the BEST checkpoint model saved during training
        if best_model_path.exists():
            best_model = tf.keras.models.load_model(str(best_model_path))
            logger.info(f"Loaded best checkpoint model from {best_model_path}")
        else:
            best_model = model
            best_model.save(str(best_model_path))

        # Also save final model
        final_model_path = self.models_dir / "final_model.keras"
        model.save(str(final_model_path))

        history_dict = {
            "loss": [float(v) for v in history.history.get("loss", [])],
            "val_loss": [float(v) for v in history.history.get("val_loss", [])],
            "accuracy": [float(v) for v in history.history.get("accuracy", [])],
            "val_accuracy": [float(v) for v in history.history.get("val_accuracy", [])],
            "epochs_trained": len(history.history.get("loss", [])),
            "best_val_accuracy": float(max(history.history.get("val_accuracy", [0]))),
        }

        print("\n" + "=" * 50)
        print("  TRAINING COMPLETE")
        print(f"  Best Val Accuracy: {history_dict['best_val_accuracy'] * 100:.2f}%")
        print(f"  Best Model Saved:  {best_model_path}")
        print("=" * 50 + "\n")

        return best_model, history_dict

"""
SignBridge AI — Core Configuration

All application settings are loaded from environment variables with sensible defaults.
Never hardcode configuration values elsewhere in the application.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import List
import os


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Application
    app_env: str = Field(default="development", description="Application environment")
    demo_mode: bool = Field(default=True, description="Run in demo mode with mock predictions")

    # Model
    model_path: str = Field(default="../models/isl_lstm_v1.keras", description="Path to trained model")
    model_name: str = Field(default="ISL-LSTM-v1", description="Model identifier")

    # Recognition
    sequence_length: int = Field(default=30, description="Number of frames in sequence buffer")
    confidence_threshold: float = Field(default=0.75, description="Minimum confidence to accept prediction")
    smoothing_window: int = Field(default=5, description="Rolling prediction window size")
    word_cooldown_ms: int = Field(default=1000, description="Cooldown between word commits in ms")
    prediction_smoothing: int = Field(default=5, description="Number of predictions for smoothing")

    # Features
    enable_pose: bool = Field(default=True, description="Enable pose landmark detection")
    enable_face: bool = Field(default=False, description="Enable face landmark detection")
    enable_tts: bool = Field(default=True, description="Enable text-to-speech")

    # Server
    backend_host: str = Field(default="0.0.0.0", description="Backend host")
    backend_port: int = Field(default=8000, description="Backend port")
    cors_origins: str = Field(
        default="http://localhost:5173,http://localhost:3000",
        description="Comma-separated CORS origins"
    )

    @property
    def cors_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",")]

    @property
    def num_hand_landmarks(self) -> int:
        """21 landmarks per hand × 3 coordinates (x, y, z)."""
        return 21 * 3

    @property
    def num_pose_landmarks(self) -> int:
        """33 pose landmarks × 4 values (x, y, z, visibility)."""
        return 33 * 4 if self.enable_pose else 0

    @property
    def num_face_landmarks(self) -> int:
        """468 face landmarks × 3 coordinates — only a subset used."""
        return 0  # Face landmarks disabled for now

    @property
    def total_features(self) -> int:
        """Total feature vector size per frame."""
        # Left hand (21×3) + Right hand (21×3) + Pose (33×4 if enabled)
        features = self.num_hand_landmarks * 2  # Both hands
        if self.enable_pose:
            features += self.num_pose_landmarks
        return features

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Singleton settings instance
settings = Settings()

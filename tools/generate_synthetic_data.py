"""
SignBridge AI — Synthetic Video Dataset Generator

Generates sample sign language MP4 videos in data/raw/
for testing the end-to-end automated training pipeline.
"""

import os
import cv2
import numpy as np
from pathlib import Path


def generate_sign_video(output_path: str, sign_name: str, duration_sec: float = 2.0, fps: int = 30):
    """Generates a synthetic MP4 sign video with animated hand landmarks."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    width, height = 640, 480
    total_frames = int(duration_sec * fps)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for frame_idx in range(total_frames):
        # Create dark background
        img = np.full((height, width, 3), (30, 20, 15), dtype=np.uint8)

        t = frame_idx / total_frames

        # Draw body pose lines
        shoulder_left = (220, 250)
        shoulder_right = (420, 250)
        cv2.line(img, shoulder_left, shoulder_right, (180, 180, 180), 3)

        # Draw animated hand according to sign
        if sign_name == "HELLO":
            # Hand waving motion
            hand_x = int(320 + np.sin(t * np.pi * 4) * 80)
            hand_y = int(180 + np.cos(t * np.pi * 2) * 20)
        elif sign_name == "THANK_YOU":
            # Hand moving from chin to forward
            hand_x = 320
            hand_y = int(160 + t * 120)
        else:  # YES
            # Fist nodding motion
            hand_x = 320
            hand_y = int(240 + np.sin(t * np.pi * 6) * 30)

        # Draw hand wrist and 5 fingers
        wrist = (hand_x, hand_y)
        cv2.circle(img, wrist, 12, (255, 200, 50), -1)

        for finger_i in range(5):
            angle = (finger_i - 2) * 0.3 - np.pi / 2
            tip_x = int(hand_x + np.cos(angle) * 45)
            tip_y = int(hand_y + np.sin(angle) * 45)
            cv2.line(img, wrist, (tip_x, tip_y), (255, 100, 200), 4)
            cv2.circle(img, (tip_x, tip_y), 6, (0, 255, 255), -1)

        cv2.putText(
            img, f"ISL SIGN: {sign_name}", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
        )

        out.write(img)

    out.release()
    print(f"[OK] Generated sample video: {output_path}")


def main():
    raw_dir = Path("data/raw")
    signs = ["HELLO", "THANK_YOU", "YES"]
    videos_per_sign = 6

    print("\nGenerating sample sign language dataset in data/raw/...")

    for sign in signs:
        sign_dir = raw_dir / sign
        for i in range(1, videos_per_sign + 1):
            file_path = sign_dir / f"video_{i:03d}.mp4"
            if not file_path.exists():
                generate_sign_video(str(file_path), sign, duration_sec=2.0, fps=30)

    print("\nSample dataset ready in data/raw/!")


if __name__ == "__main__":
    main()

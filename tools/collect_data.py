"""
SignBridge AI — Data Collection Tool

Interactive CLI tool to collect sign language training data using a webcam.
Records MediaPipe landmark sequences and saves them as .npy files.

Usage:
    python tools/collect_data.py

This tool will:
1. Open your webcam
2. Ask for a sign name
3. Show a countdown
4. Record landmark sequences
5. Save sequences as numpy arrays
6. Repeat until you're done
"""

import os
import sys
import time
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp


def setup_mediapipe():
    """Initialize MediaPipe Hands and Pose."""
    mp_hands = mp.solutions.hands
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    )

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    return hands, pose, mp_hands, mp_pose, mp_drawing


def extract_landmarks(results_hands, results_pose, enable_pose=True):
    """
    Extract and normalize landmarks from MediaPipe results.

    Returns:
        Feature vector as a 1D numpy array
    """
    features = []

    # Left hand (21 landmarks × 3 = 63)
    left_hand = [0.0] * 63
    # Right hand (21 landmarks × 3 = 63)
    right_hand = [0.0] * 63

    if results_hands.multi_hand_landmarks and results_hands.multi_handedness:
        for hand_landmarks, handedness in zip(
            results_hands.multi_hand_landmarks,
            results_hands.multi_handedness,
        ):
            label = handedness.classification[0].label
            coords = []
            for lm in hand_landmarks.landmark:
                coords.extend([lm.x, lm.y, lm.z])

            # Normalize: center on wrist, scale by max distance
            coords = np.array(coords).reshape(-1, 3)
            wrist = coords[0].copy()
            coords = coords - wrist
            max_dist = np.max(np.linalg.norm(coords, axis=1))
            if max_dist > 1e-6:
                coords = coords / max_dist
            coords = coords.flatten().tolist()

            if label == "Left":
                left_hand = coords
            else:
                right_hand = coords

    features.extend(left_hand)
    features.extend(right_hand)

    # Pose (33 landmarks × 4 = 132)
    if enable_pose:
        pose_features = [0.0] * 132
        if results_pose.pose_landmarks:
            coords = []
            for lm in results_pose.pose_landmarks.landmark:
                coords.extend([lm.x, lm.y, lm.z, lm.visibility])

            coords = np.array(coords).reshape(-1, 4)
            # Center on midpoint between shoulders
            left_shoulder = coords[11, :3]
            right_shoulder = coords[12, :3]
            center = (left_shoulder + right_shoulder) / 2

            left_hip = coords[23, :3]
            right_hip = coords[24, :3]
            hip_center = (left_hip + right_hip) / 2
            torso_height = np.linalg.norm(center - hip_center)

            normalized = coords.copy()
            normalized[:, :3] -= center
            if torso_height > 1e-6:
                normalized[:, :3] /= torso_height

            pose_features = normalized.flatten().tolist()

        features.extend(pose_features)

    return np.array(features, dtype=np.float32)


def collect_data(args):
    """Main data collection loop."""
    hands, pose, mp_hands, mp_pose, mp_drawing = setup_mediapipe()

    # Setup directories
    data_dir = Path(args.output_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Open webcam
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("ERROR: Cannot open camera")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n" + "=" * 50)
    print("  SignBridge AI — Data Collection Tool")
    print("=" * 50)
    print(f"\n  Sequence length: {args.sequence_length} frames")
    print(f"  Output: {data_dir}")
    print(f"  Camera: {args.camera}")
    print("\n  Controls:")
    print("    s  — Start recording")
    print("    q  — Quit")
    print("    n  — Change sign name")
    print("=" * 50)

    sign_name = ""
    recording = False
    countdown = 0
    countdown_start = 0
    sequence = []
    total_collected = {}

    # Count existing samples
    for d in data_dir.iterdir():
        if d.is_dir():
            count = len(list(d.glob("*.npy")))
            if count > 0:
                total_collected[d.name] = count

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip for selfie view
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process with MediaPipe
        results_hands = hands.process(rgb)
        results_pose = pose.process(rgb)

        # Draw landmarks
        if results_hands.multi_hand_landmarks:
            for hand_lm in results_hands.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_lm, mp_hands.HAND_CONNECTIONS
                )

        if results_pose.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame, results_pose.pose_landmarks, mp_pose.POSE_CONNECTIONS
            )

        # Countdown phase
        if countdown > 0:
            elapsed = time.time() - countdown_start
            remaining = countdown - int(elapsed)
            if remaining > 0:
                cv2.putText(
                    frame, str(remaining), (280, 280),
                    cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 255, 255), 8,
                )
            else:
                countdown = 0
                recording = True
                sequence = []
                print("  RECORDING...")

        # Recording phase
        if recording:
            features = extract_landmarks(results_hands, results_pose, args.enable_pose)
            sequence.append(features)

            # Progress bar
            progress = len(sequence) / args.sequence_length
            bar_width = 400
            cv2.rectangle(frame, (120, 440), (120 + bar_width, 460), (50, 50, 50), -1)
            cv2.rectangle(frame, (120, 440), (120 + int(bar_width * progress), 460), (0, 255, 200), -1)
            cv2.putText(
                frame, f"Recording: {len(sequence)}/{args.sequence_length}",
                (120, 435), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 200), 1,
            )

            if len(sequence) >= args.sequence_length:
                recording = False
                # Save sequence
                sign_dir = data_dir / sign_name
                sign_dir.mkdir(parents=True, exist_ok=True)

                existing = len(list(sign_dir.glob("*.npy")))
                filename = sign_dir / f"sequence_{existing + 1:04d}.npy"
                np.save(str(filename), np.array(sequence))

                total_collected[sign_name] = total_collected.get(sign_name, 0) + 1
                print(f"  ✅ Saved: {filename}")
                print(f"  Samples for '{sign_name}': {total_collected[sign_name]}")

        # Display info
        cv2.putText(
            frame, f"Sign: {sign_name or '(press n to set)'}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
        )

        status = "RECORDING" if recording else "READY" if sign_name else "SET SIGN NAME"
        color = (0, 0, 255) if recording else (0, 255, 0) if sign_name else (0, 165, 255)
        cv2.putText(
            frame, status, (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
        )

        # Show totals
        y = 90
        for name, count in sorted(total_collected.items()):
            cv2.putText(
                frame, f"{name}: {count}", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1,
            )
            y += 20

        cv2.imshow("SignBridge AI — Data Collector", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("n"):
            sign_name = input("\n  Enter sign name (e.g., HELLO): ").strip().upper()
            sign_name = sign_name.replace(" ", "_")
            print(f"  Sign set to: {sign_name}\n")
        elif key == ord("s") and sign_name and not recording and countdown == 0:
            countdown = args.countdown
            countdown_start = time.time()
            print(f"\n  Get ready... {countdown}")

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    pose.close()

    # Save metadata
    metadata = {
        "signs": list(total_collected.keys()),
        "samples": total_collected,
        "sequence_length": args.sequence_length,
        "enable_pose": args.enable_pose,
        "total_sequences": sum(total_collected.values()),
    }
    meta_path = data_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n" + "=" * 50)
    print("  Collection complete!")
    print(f"  Total sequences: {sum(total_collected.values())}")
    print(f"  Signs: {len(total_collected)}")
    print(f"  Metadata saved to: {meta_path}")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SignBridge AI Data Collector")
    parser.add_argument("--output-dir", default="data/raw", help="Output directory")
    parser.add_argument("--sequence-length", type=int, default=30, help="Frames per sequence")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--countdown", type=int, default=3, help="Countdown seconds")
    parser.add_argument("--enable-pose", action="store_true", default=True, help="Include pose landmarks")
    args = parser.parse_args()
    collect_data(args)

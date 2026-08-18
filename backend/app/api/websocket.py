"""
SignBridge AI — WebSocket API for Real-time Prediction

Handles streaming landmark data from the browser and returning predictions.
Each connection gets its own inference engine with independent sequence buffer and smoother.
"""

import json
import time
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from app.inference.engine import create_engine
from app.core.logger import logger

router = APIRouter(tags=["websocket"])


@router.websocket("/ws/predict")
async def websocket_predict(websocket: WebSocket):
    """
    WebSocket endpoint for real-time sign prediction.

    Client sends:
        {
            "type": "landmarks",
            "left_hand": [...],
            "right_hand": [...],
            "pose": [...],
            "timestamp": 123456789
        }

    Server responds:
        {
            "type": "prediction",
            "frame": 42,
            "buffer_progress": 0.73,
            "raw_prediction": {...},
            "committed_sign": "HELLO",  // only when a sign is confirmed
            ...
        }
    """
    await websocket.accept()
    engine = create_engine()
    logger.info("WebSocket client connected")

    try:
        while True:
            # Receive landmark data
            raw = await websocket.receive_text()
            data = json.loads(raw)

            msg_type = data.get("type", "landmarks")

            if msg_type == "landmarks":
                # Process landmarks through inference pipeline
                result = engine.process_landmarks(
                    left_hand=data.get("left_hand"),
                    right_hand=data.get("right_hand"),
                    pose=data.get("pose"),
                )

                # Send back prediction result
                response = {
                    "type": "prediction",
                    "frame": result.get("frame", 0),
                    "buffer_progress": result.get("buffer_progress", 0),
                    "buffer_frames": result.get("buffer_frames", 0),
                    "sequence_length": result.get("sequence_length", 30),
                    "has_left_hand": result.get("has_left_hand", False),
                    "has_right_hand": result.get("has_right_hand", False),
                    "has_pose": result.get("has_pose", False),
                    "timestamp": time.time(),
                }

                # Include raw prediction if available
                if result.get("raw_prediction"):
                    response["raw_prediction"] = result["raw_prediction"]

                # Include committed sign if one was confirmed
                if result.get("committed_sign"):
                    response["committed_sign"] = result["committed_sign"]
                    response["committed_confidence"] = result.get("committed_confidence", 0)
                    response["is_demo"] = result.get("is_demo", True)

                await websocket.send_text(json.dumps(response))

            elif msg_type == "reset":
                engine.reset()
                await websocket.send_text(json.dumps({"type": "reset", "status": "ok"}))

            elif msg_type == "ping":
                await websocket.send_text(json.dumps({"type": "pong", "timestamp": time.time()}))

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        try:
            await websocket.close(code=1011, reason=str(e))
        except Exception:
            pass

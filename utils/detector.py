"""
detector.py - YOLOv8 Object Detection Utility
=============================================
This module handles:
  - Loading the YOLOv8 nano model
  - Processing uploaded images
  - Running object detection
  - Drawing bounding boxes with labels & confidence
  - Saving the annotated output image
"""

import cv2
import numpy as np
import os
import time
from pathlib import Path
from ultralytics import YOLO

# ──────────────────────────────────────────────
# Model path (yolov8n.pt sits at project root)
# ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "yolov8n.pt"

# ──────────────────────────────────────────────
# Colour palette for bounding boxes
# (one vibrant colour per class index, cycling)
# ──────────────────────────────────────────────
COLORS = [
    (0, 255, 127),   # Spring green
    (255, 99, 71),   # Tomato
    (30, 144, 255),  # Dodger blue
    (255, 215, 0),   # Gold
    (186, 85, 211),  # Medium orchid
    (0, 206, 209),   # Dark turquoise
    (255, 140, 0),   # Dark orange
    (50, 205, 50),   # Lime green
    (220, 20, 60),   # Crimson
    (100, 149, 237), # Cornflower blue
]


class ObjectDetector:
    """Wraps a YOLOv8 model and exposes a detect() method."""

    def __init__(self, model_path: str = str(MODEL_PATH), confidence: float = 0.40):
        """
        Args:
            model_path  : Path to the .pt weights file.
            confidence  : Minimum confidence score to keep a detection.
        """
        self.confidence = confidence
        print(f"[Detector] Loading model from: {model_path}")
        # Ultralytics will auto-download if the file is absent
        self.model = YOLO(model_path)
        self.class_names = self.model.names  # dict {int: str}
        print(f"[Detector] Model loaded. Classes: {len(self.class_names)}")

    # ------------------------------------------------------------------
    def detect(self, image_path: str, output_path: str, confidence: float = None) -> dict:
        """
        Run YOLOv8 detection on *image_path* and write the annotated
        result to *output_path*.

        Returns a dict:
          {
            "success"       : bool,
            "detections"    : [ {"label": str, "confidence": float,
                                  "bbox": [x1,y1,x2,y2]}, … ],
            "object_count"  : int,
            "inference_time": float,   # seconds
            "output_path"   : str,
            "error"         : str | None
          }
        """
        conf_to_use = confidence if confidence is not None else self.confidence
        
        # ── 1. Load image ──────────────────────────────────────────────
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"[Detector Error] Could not read image at: {image_path}")
            return {"success": False, "error": "Could not read the uploaded image."}

        start = time.perf_counter()

        # ── 2. Run inference ───────────────────────────────────────────
        print(f"[Detector] Running inference on {os.path.basename(image_path)} at conf={conf_to_use}...")
        results = self.model.predict(
            source=frame,
            conf=conf_to_use,
            verbose=False,          # suppress console spam
            device="cpu",           # always CPU — safe on all hosts
        )

        elapsed = time.perf_counter() - start

        # ── 3. Parse detections ────────────────────────────────────────
        detections = []
        annotated = frame.copy()

        result = results[0]  # single image → first (only) result

        if result.boxes is not None:
            boxes  = result.boxes.xyxy.cpu().numpy()   # [N, 4]
            confs  = result.boxes.conf.cpu().numpy()   # [N]
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)  # [N]

            for box, conf, cls_id in zip(boxes, confs, cls_ids):
                x1, y1, x2, y2 = map(int, box)
                label  = self.class_names.get(cls_id, f"class_{cls_id}")
                color  = COLORS[cls_id % len(COLORS)]

                # Record detection
                detections.append({
                    "label"     : label,
                    "confidence": round(float(conf) * 100, 1),
                    "bbox"      : [x1, y1, x2, y2],
                })

                # Draw filled rectangle for label background
                text   = f"{label}  {conf*100:.1f}%"
                font   = cv2.FONT_HERSHEY_SIMPLEX
                scale  = max(0.5, min(0.8, (x2 - x1) / 300))
                thick  = 2

                (tw, th), baseline = cv2.getTextSize(text, font, scale, thick)

                # Bounding box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

                # Label pill background
                pill_y1 = max(0, y1 - th - baseline - 8)
                pill_y2 = y1
                cv2.rectangle(annotated, (x1, pill_y1), (x1 + tw + 8, pill_y2), color, -1)

                # Label text (dark for contrast)
                cv2.putText(
                    annotated, text,
                    (x1 + 4, max(th, y1 - baseline - 4)),
                    font, scale,
                    (20, 20, 20),   # near-black text on coloured pill
                    thick, cv2.LINE_AA,
                )

        # ── 4. Save annotated image ────────────────────────────────────
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, annotated)

        print(f"[Detector] Found {len(detections)} objects in {elapsed:.3f}s")

        return {
            "success"       : True,
            "detections"    : detections,
            "object_count"  : len(detections),
            "inference_time": round(elapsed, 3),
            "output_path"   : output_path,
            "error"         : None,
        }


# ──────────────────────────────────────────────
# Singleton – reuse the same loaded model across
# all Flask requests (avoids reloading overhead)
# ──────────────────────────────────────────────
_detector_instance: ObjectDetector | None = None


def get_detector(confidence: float = 0.40) -> ObjectDetector:
    """Return the cached ObjectDetector, creating it on first call."""
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = ObjectDetector(confidence=confidence)
    return _detector_instance

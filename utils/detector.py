import cv2
import numpy as np
import os
import time
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "yolov8n.pt"

COLORS = [
    (0, 255, 127),
    (255, 99, 71),
    (30, 144, 255),
    (255, 215, 0),
    (186, 85, 211),
]

class ObjectDetector:

    def __init__(self, confidence=0.40):

        self.confidence = confidence

        print("\n[Detector] Initializing YOLO model...")

        try:

            # Auto download if missing
            if MODEL_PATH.exists():
                print(f"[Detector] Using local model: {MODEL_PATH}")
                self.model = YOLO(str(MODEL_PATH))
            else:
                print("[Detector] Local model not found. Downloading yolov8n.pt")
                self.model = YOLO("yolov8n.pt")

            self.class_names = self.model.names

            print("[Detector] Model loaded successfully")

        except Exception as e:
            print("[Detector ERROR]", str(e))
            raise Exception(f"YOLO model failed to load: {str(e)}")

    def detect(self, image_path, output_path, confidence=None):

        try:

            conf = confidence if confidence else self.confidence

            print(f"\n[Detector] Reading image: {image_path}")

            frame = cv2.imread(image_path)

            if frame is None:
                return {
                    "success": False,
                    "error": "Failed to read image."
                }

            start = time.time()

            print("[Detector] Running inference...")

            results = self.model.predict(
                source=frame,
                conf=conf,
                verbose=False,
                device="cpu"
            )

            elapsed = round(time.time() - start, 3)

            detections = []

            annotated = frame.copy()

            result = results[0]

            if result.boxes is not None:

                boxes = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                cls_ids = result.boxes.cls.cpu().numpy().astype(int)

                for box, score, cls_id in zip(boxes, confs, cls_ids):

                    x1, y1, x2, y2 = map(int, box)

                    label = self.class_names.get(cls_id, str(cls_id))

                    color = COLORS[cls_id % len(COLORS)]

                    detections.append({
                        "label": label,
                        "confidence": round(float(score) * 100, 1),
                        "bbox": [x1, y1, x2, y2]
                    })

                    text = f"{label} {score*100:.1f}%"

                    cv2.rectangle(
                        annotated,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2
                    )

                    cv2.putText(
                        annotated,
                        text,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )

            print(f"[Detector] Saving output: {output_path}")

            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            success = cv2.imwrite(output_path, annotated)

            if not success:
                return {
                    "success": False,
                    "error": "Failed to save output image."
                }

            print(f"[Detector] Detection completed in {elapsed}s")

            return {
                "success": True,
                "detections": detections,
                "object_count": len(detections),
                "inference_time": elapsed,
                "output_path": output_path,
                "error": None
            }

        except Exception as e:

            print("\n[Detector ERROR]")
            print(str(e))

            return {
                "success": False,
                "error": str(e)
            }


_detector_instance = None


def get_detector(confidence=0.40):

    global _detector_instance

    if _detector_instance is None:
        _detector_instance = ObjectDetector(confidence)

    return _detector_instance

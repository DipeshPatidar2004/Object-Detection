"""
app.py - Flask Application Entry Point
======================================
Routes:
  GET  /           → serve the main HTML page
  POST /detect     → receive uploaded image, run YOLO, return JSON result
  GET  /download/<filename> → download a detected output image
"""

import os
import uuid
from pathlib import Path

from flask import (
    Flask,
    request,
    jsonify,
    render_template,
    send_from_directory,
    abort,
)
from werkzeug.utils import secure_filename

# Import detector utility
from utils.detector import get_detector

# ──────────────────────────────────────────────
# App configuration
# ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
OUTPUT_FOLDER = BASE_DIR / "static" / "outputs"

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["OUTPUT_FOLDER"] = str(OUTPUT_FOLDER)

app.secret_key = os.environ.get(
    "SECRET_KEY",
    "yolov8-secret-key"
)

# Create folders
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    """Check allowed file extension."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def unique_filename(filename: str) -> str:
    """Generate unique safe filename."""
    safe_name = secure_filename(filename)
    return f"{uuid.uuid4().hex}_{safe_name}"


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.route("/")
def index():
    """Home page."""
    return render_template("index.html")


@app.route("/detect", methods=["POST"])
def detect():
    """Object detection API."""

    try:
        print("\n========== DETECT API CALLED ==========")

        # ─────────────────────────────────────
        # Validate uploaded file
        # ─────────────────────────────────────
        if "file" not in request.files:
            print("[ERROR] No file key found")

            return jsonify({
                "success": False,
                "error": "No file uploaded."
            }), 400

        file = request.files["file"]

        if file.filename == "":
            print("[ERROR] Empty filename")

            return jsonify({
                "success": False,
                "error": "No file selected."
            }), 400

        if not allowed_file(file.filename):
            print("[ERROR] Invalid file type")

            return jsonify({
                "success": False,
                "error": f"Allowed file types: {', '.join(ALLOWED_EXTENSIONS)}"
            }), 400

        print(f"[INFO] Uploaded file: {file.filename}")

        # ─────────────────────────────────────
        # Confidence threshold
        # ─────────────────────────────────────
        try:
            confidence = float(request.form.get("confidence", 0.40))
            confidence = max(0.05, min(0.95, confidence))
        except Exception:
            confidence = 0.40

        print(f"[INFO] Confidence: {confidence}")

        # ─────────────────────────────────────
        # Save uploaded image
        # ─────────────────────────────────────
        filename = unique_filename(file.filename)

        upload_path = UPLOAD_FOLDER / filename

        file.save(str(upload_path))

        print(f"[INFO] File saved: {upload_path}")

        # ─────────────────────────────────────
        # Output file
        # ─────────────────────────────────────
        output_filename = f"detected_{filename}"

        output_path = OUTPUT_FOLDER / output_filename

        # ─────────────────────────────────────
        # Run YOLO Detection
        # ─────────────────────────────────────
        print("[INFO] Loading detector...")

        detector = get_detector(confidence=confidence)

        print("[INFO] Running detection...")

        result = detector.detect(
            str(upload_path),
            str(output_path),
            confidence=confidence
        )

        print("[INFO] Detection completed")

        # ─────────────────────────────────────
        # Validate detection result
        # ─────────────────────────────────────
        if not isinstance(result, dict):
            return jsonify({
                "success": False,
                "error": "Invalid detector response."
            }), 500

        if not result.get("success", False):
            return jsonify(result), 422

        # ─────────────────────────────────────
        # Success response
        # ─────────────────────────────────────
        return jsonify({
            "success": True,
            "uploaded_url": f"/static/uploads/{filename}",
            "output_url": f"/static/outputs/{output_filename}",
            "output_filename": output_filename,
            "detections": result.get("detections", []),
            "object_count": result.get("object_count", 0),
            "inference_time": result.get("inference_time", 0),
            "error": None,
        })

    except Exception as e:
        print("\n========== SERVER ERROR ==========")
        print(str(e))

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route("/download/<filename>")
def download(filename: str):
    """Download detected image."""

    safe_name = secure_filename(filename)

    filepath = OUTPUT_FOLDER / safe_name

    if not filepath.exists():
        abort(404)

    return send_from_directory(
        str(OUTPUT_FOLDER),
        safe_name,
        as_attachment=True,
        download_name=safe_name,
    )


# ──────────────────────────────────────────────
# Run App
# ──────────────────────────────────────────────
if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    debug = os.environ.get(
        "DEBUG",
        "false"
    ).lower() == "true"

    print(f"\n[APP] Flask starting on port {port}")

    app.run(
        host="0.0.0.0",
        port=port,
        debug=debug
    )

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
import json
from pathlib import Path

from flask import (
    Flask, request, jsonify,
    render_template, send_from_directory, abort,
)
from werkzeug.utils import secure_filename

# Import our detector utility
from utils.detector import get_detector

# ──────────────────────────────────────────────
# App configuration
# ──────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
OUTPUT_FOLDER = BASE_DIR / "static" / "outputs"

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024   # 16 MB upload limit

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["UPLOAD_FOLDER"]      = str(UPLOAD_FOLDER)
app.config["OUTPUT_FOLDER"]      = str(OUTPUT_FOLDER)
app.secret_key = os.environ.get("SECRET_KEY", "yolov8-flask-secret-key-2024")

# Create directories if they don't exist
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    """Return True if the file extension is in the allowed set."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def unique_filename(original: str) -> str:
    """Prefix the original (secure) filename with a UUID to avoid collisions."""
    safe = secure_filename(original)
    return f"{uuid.uuid4().hex}_{safe}"


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main detection page."""
    return render_template("index.html")


@app.route("/detect", methods=["POST"])
def detect():
    """
    Endpoint: POST /detect
    ----------------------
    Expects a multipart/form-data request with:
      - file       : image file
      - confidence : float 0–1 (optional, default 0.40)

    Returns JSON:
      {
        "success"        : bool,
        "uploaded_url"   : str,      # /static/uploads/<filename>
        "output_url"     : str,      # /static/outputs/<filename>
        "output_filename": str,
        "detections"     : [...],
        "object_count"   : int,
        "inference_time" : float,
        "error"          : str | null
      }
    """

    # ── Validate file presence ─────────────────────────────────────────
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file part in request."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"success": False, "error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "error": f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        }), 400

    # ── Read confidence threshold ──────────────────────────────────────
    try:
        confidence = float(request.form.get("confidence", 0.40))
        confidence = max(0.05, min(0.95, confidence))   # clamp to sane range
    except ValueError:
        confidence = 0.40

    # ── Save uploaded file ─────────────────────────────────────────────
    filename    = unique_filename(file.filename)
    upload_path = UPLOAD_FOLDER / filename
    file.save(str(upload_path))

    # ── Run detection ──────────────────────────────────────────────────
    output_filename = f"detected_{filename}"
    output_path     = OUTPUT_FOLDER / output_filename

    try:
        detector = get_detector(confidence=confidence)
        result   = detector.detect(str(upload_path), str(output_path), confidence=confidence)
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500

    if not result["success"]:
        return jsonify(result), 422

    # ── Return JSON response ───────────────────────────────────────────
    return jsonify({
        "success"        : True,
        "uploaded_url"   : f"/static/uploads/{filename}",
        "output_url"     : f"/static/outputs/{output_filename}",
        "output_filename": output_filename,
        "detections"     : result["detections"],
        "object_count"   : result["object_count"],
        "inference_time" : result["inference_time"],
        "error"          : None,
    })


@app.route("/download/<filename>")
def download(filename: str):
    """Serve a detected output image as a file download."""
    safe = secure_filename(filename)
    output_dir = str(OUTPUT_FOLDER)
    filepath   = Path(output_dir) / safe

    if not filepath.exists():
        abort(404)

    return send_from_directory(
        output_dir, safe,
        as_attachment=True,
        download_name=safe,
    )


# ──────────────────────────────────────────────
# Run
# ──────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    # debug=False for production; set DEBUG env var for development
    debug = os.environ.get("DEBUG", "false").lower() == "true"
    print(f"[App] Starting Flask on http://0.0.0.0:{port}  debug={debug}")
    app.run(host="0.0.0.0", port=port, debug=debug)

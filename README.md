# 🎯 Real-Time Object Detection Web App

> **YOLOv8 + Flask + OpenCV** — Upload an image, detect every object in it, download the result.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Flask](https://img.shields.io/badge/Flask-2.3-lightgrey?logo=flask)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8-green?logo=opencv)
![License](https://img.shields.io/badge/License-MIT-orange)

---

## ✨ Features

| Feature | Details |
|---|---|
| 🚀 Fast inference | YOLOv8 Nano (~3 ms/image on CPU) |
| 📦 80 object classes | COCO dataset — person, car, dog, chair… |
| 🎨 Bounding boxes | Coloured by class, with label & confidence |
| 📊 Confidence filter | Adjustable 5 – 95% threshold slider |
| 🌑 Dark UI | Professional glassmorphism design |
| 📥 Download output | One-click download of the annotated image |
| 🖱️ Drag & drop | Or browse to pick a file |
| ☁️ Deployable | Render-ready with `Procfile` |

---

## 🗂️ Project Structure

```
Object Detection/
│
├── app.py                  # Flask routes & file handling
├── requirements.txt        # Python dependencies
├── Procfile                # Render/Heroku deployment
├── yolov8n.pt              # YOLOv8 nano weights (auto-downloaded)
│
├── static/
│   ├── css/
│   │   └── style.css       # Dark-theme stylesheet
│   ├── uploads/            # Temporarily stored uploaded images
│   └── outputs/            # Annotated output images
│
├── templates/
│   └── index.html          # Single-page frontend
│
└── utils/
    ├── __init__.py
    └── detector.py         # YOLOv8 detection logic
```

---

## 🚀 Quick Start (Local)

### 1 — Clone & set up a virtual environment

```bash
git clone https://github.com/YOUR_USERNAME/yolov8-flask-detector.git
cd yolov8-flask-detector

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 2 — Install dependencies

```bash
pip install -r requirements.txt
```

> The **yolov8n.pt** weights (~6 MB) are downloaded automatically from Ultralytics on
> the very first run. You can also place the file manually in the project root.

### 3 — Run the app

```bash
python app.py
```

Open **http://localhost:5000** in your browser.

---

## ☁️ Deploy to Render (Free Tier)

### Step-by-step

1. **Push to GitHub**
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git remote add origin https://github.com/YOUR_USERNAME/yolov8-flask-detector.git
   git push -u origin main
   ```

2. **Create a new Web Service on [Render](https://render.com)**
   - Connect your GitHub repo
   - Set **Runtime** → `Python 3`
   - Set **Build Command** → `pip install -r requirements.txt`
   - Set **Start Command** → `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --timeout 120`

3. **Environment Variables** (optional)
   | Key | Value |
   |---|---|
   | `SECRET_KEY` | any random string |
   | `DEBUG` | `false` |

4. Click **Create Web Service** — Render will build and deploy automatically.

> **Note:** Render's free tier may spin down after 15 min of inactivity. The first request
> after spin-down takes ~30 s as the model reloads.

---

## 🔧 Configuration

| Setting | Where | Default |
|---|---|---|
| Confidence threshold | Slider in UI | 40% |
| Max upload size | `app.py` → `MAX_CONTENT_LENGTH` | 16 MB |
| Model path | `utils/detector.py` → `MODEL_PATH` | `yolov8n.pt` |
| Device | `utils/detector.py` → `detect()` | CPU |

To switch to a larger model (e.g. yolov8s.pt) simply change `MODEL_PATH`.

---

## 📡 API Reference

### `POST /detect`

| Field | Type | Description |
|---|---|---|
| `file` | `File` | Image to process |
| `confidence` | `float` 0–1 | Minimum confidence (default 0.40) |

**Response (JSON)**

```json
{
  "success": true,
  "uploaded_url": "/static/uploads/<uuid>_image.jpg",
  "output_url": "/static/outputs/detected_<uuid>_image.jpg",
  "output_filename": "detected_<uuid>_image.jpg",
  "object_count": 3,
  "inference_time": 0.045,
  "detections": [
    { "label": "person", "confidence": 91.2, "bbox": [12, 34, 200, 400] },
    { "label": "car",    "confidence": 87.5, "bbox": [210, 60, 520, 310] }
  ],
  "error": null
}
```

### `GET /download/<filename>`

Returns the annotated output image as a file attachment.

---

## 🧰 Tech Stack

- **Backend:** Python 3.10+, Flask 2.3, Werkzeug
- **AI / ML:** [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (nano)
- **Image processing:** OpenCV 4.8, NumPy, Pillow
- **Frontend:** Vanilla HTML5, CSS3 (no frameworks)
- **Deployment:** Gunicorn, Render

---

## 📄 License

MIT © 2024 — Free to use, modify, and distribute.

---

## 🌟 GitHub Description

> Real-time web-based object detection using **YOLOv8 Nano** and **Flask**. Upload any image, 
> get instant bounding-box annotations with labels & confidence scores. Dark-themed, 
> responsive UI with drag-and-drop upload and one-click download. Deployable to Render.

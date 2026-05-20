"""
Fire Detection Web App — drag & drop image, get detection result.
Usage: python app.py   then open http://127.0.0.1:5000
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import io
import base64
import cv2
import numpy as np
from flask import Flask, request, render_template_string

from models.fire_detector import FireDetector
from utils.logging_config import logger

app = Flask(__name__)
detector = FireDetector(weights_path="checkpoints/fire_detector.pt")
logger.info("Detector loaded. Ready.")

HTML = """
<!DOCTYPE html>
<html>
<head>
<title>Fire Alarm — Drag & Drop</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: 'Segoe UI', sans-serif; background: #1a1a2e; color: #eee; min-height: 100vh; }
.header { background: #16213e; padding: 20px; text-align: center; border-bottom: 3px solid #e94560; }
.header h1 { font-size: 1.8em; color: #e94560; }
.header p { color: #888; margin-top: 5px; }
.container { max-width: 1200px; margin: 30px auto; display: flex; gap: 20px; flex-wrap: wrap; padding: 0 20px; }
.panel { flex: 1; min-width: 400px; background: #16213e; border-radius: 12px; padding: 20px; }
.panel h2 { font-size: 1.1em; margin-bottom: 15px; color: #aaa; }
.drop-zone { border: 3px dashed #555; border-radius: 12px; padding: 60px 20px; text-align: center; cursor: pointer; transition: 0.2s; }
.drop-zone:hover, .drop-zone.active { border-color: #e94560; background: rgba(233,69,96,0.05); }
.drop-zone input { display: none; }
.drop-zone .icon { font-size: 3em; margin-bottom: 10px; }
.drop-zone p { color: #888; }
.preview { max-width: 100%; border-radius: 8px; margin-top: 15px; display: none; }
.result { max-width: 100%; border-radius: 8px; margin-top: 15px; display: none; }
.info { margin-top: 10px; padding: 12px; border-radius: 8px; font-size: 0.95em; display: none; }
.info.fire { background: rgba(233,69,96,0.2); border: 1px solid #e94560; color: #e94560; }
.info.ok { background: rgba(0,200,100,0.15); border: 1px solid #00c864; color: #00c864; }
.loading { display: none; text-align: center; padding: 20px; color: #aaa; }
.spinner { border: 3px solid #333; border-top: 3px solid #e94560; border-radius: 50%; width: 40px; height: 40px; animation: spin 0.8s linear infinite; margin: 10px auto; }
@keyframes spin { to { transform: rotate(360deg); } }
</style>
</head>
<body>

<div class="header">
    <h1>Fire Alarm — Visual Large Model</h1>
    <p>YOLOv8s + ConvNeXt-Tiny | Drag & drop image to detect</p>
</div>

<div class="container">
    <div class="panel">
        <h2>Input</h2>
        <div class="drop-zone" id="dropZone">
            <div class="icon">&#128269;</div>
            <p>Drag & drop an image here</p>
            <p style="font-size:0.8em; margin-top:8px">or click to browse</p>
            <input type="file" id="fileInput" accept="image/*">
        </div>
        <img class="preview" id="preview">
        <div class="loading" id="loading"><div class="spinner"></div>Detecting...</div>
    </div>

    <div class="panel">
        <h2>Result</h2>
        <img class="result" id="result">
        <div class="info" id="info"></div>
    </div>
</div>

<script>
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const preview = document.getElementById('preview');
const result = document.getElementById('result');
const info = document.getElementById('info');
const loading = document.getElementById('loading');

dropZone.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('active'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('active'));
dropZone.addEventListener('drop', e => {
    e.preventDefault();
    dropZone.classList.remove('active');
    handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', () => handleFile(fileInput.files[0]));

function handleFile(file) {
    if (!file || !file.type.startsWith('image/')) return;
    // Preview
    const reader = new FileReader();
    reader.onload = e => {
        preview.src = e.target.result;
        preview.style.display = 'block';
    };
    reader.readAsDataURL(file);
    // Detect
    const formData = new FormData();
    formData.append('image', file);
    loading.style.display = 'block';
    result.style.display = 'none';
    info.style.display = 'none';
    fetch('/detect', { method: 'POST', body: formData })
        .then(r => r.json())
        .then(data => {
            loading.style.display = 'none';
            result.src = 'data:image/jpeg;base64,' + data.image;
            result.style.display = 'block';
            info.textContent = data.message;
            info.className = 'info ' + (data.fire ? 'fire' : 'ok');
            info.style.display = 'block';
        })
        .catch(err => {
            loading.style.display = 'none';
            info.textContent = 'Error: ' + err;
            info.className = 'info fire';
            info.style.display = 'block';
        });
}
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/detect", methods=["POST"])
def detect():
    file = request.files.get("image")
    if not file:
        return {"error": "no image"}, 400

    # Read image
    img_bytes = file.read()
    nparr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        return {"error": "cannot decode image"}, 400

    # Detect
    detections = detector.detect(frame)

    # Draw
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        conf = d["conf"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(frame, f"FIRE {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # Encode result
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    img_b64 = base64.b64encode(buf).decode()

    if detections:
        msg = f"FIRE DETECTED! Found {len(detections)} region(s)\n"
        for d in detections:
            msg += f"  - confidence: {d['conf']:.2%}\n"
        return {"image": img_b64, "message": msg, "fire": True}
    else:
        return {"image": img_b64, "message": "No fire detected.", "fire": False}


if __name__ == "__main__":
    logger.info("Starting web app at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)

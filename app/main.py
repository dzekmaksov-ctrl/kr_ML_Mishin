import base64
import io
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best.pt"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Concrete Crack Detector API",
    description="Детектирование трещин в бетоне и оценка их габаритов с помощью YOLO26n",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


model = YOLO(str(MODEL_PATH)) if MODEL_PATH.exists() else None


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    px_per_cm: Optional[float] = Form(default=None),
    conf: float = Form(default=0.25),
):
    if model is None:
        return {"error": f"Файл модели не найден: {MODEL_PATH}"}

    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    img_w, img_h = image.size

    results = model.predict(image, conf=conf, verbose=False)[0]
    annotated_bgr = results.plot()
    _, buffer = cv2.imencode(".jpg", annotated_bgr)
    image_b64 = base64.b64encode(buffer).decode("utf-8")

    detections = []
    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
        width_px = round(x2 - x1, 1)
        height_px = round(y2 - y1, 1)

        item = {
            "class": results.names[int(box.cls[0])],
            "confidence": round(float(box.conf[0]), 3),
            "bbox_px": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "width_px": width_px,
            "height_px": height_px,
        }
        if px_per_cm and px_per_cm > 0:
            item["width_cm"] = round(width_px / px_per_cm, 2)
            item["height_cm"] = round(height_px / px_per_cm, 2)

        detections.append(item)

    return {
        "image_width": img_w,
        "image_height": img_h,
        "count": len(detections),
        "detections": detections,
        "annotated_image": f"data:image/jpeg;base64,{image_b64}",
    }
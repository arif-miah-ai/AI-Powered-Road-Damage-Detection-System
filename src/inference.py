"""Decode uploads and perform serialized, lazy CPU inference."""
import io
import time
import threading
from collections import Counter
from PIL import Image, ImageOps, UnidentifiedImageError, ImageDraw
from src.settings import MODEL_PATH, CLASSES, MAX_UPLOAD, MAX_PIXELS, IMAGE_SIZE, DEVICE, MODEL_NAME, MODEL_VERSION

COLORS = ["#f97316", "#38bdf8", "#eab308", "#f43f5e"]

def decode_image(payload: bytes):
    if not payload or len(payload) > MAX_UPLOAD:
        raise ValueError("Image must be between 1 byte and 8 MiB.")
    try:
        with Image.open(io.BytesIO(payload)) as im:
            if im.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Only JPEG, PNG and WebP are supported.")
            if im.width * im.height > MAX_PIXELS:
                raise ValueError("Image exceeds the 12 megapixel limit.")
            return ImageOps.exif_transpose(im).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid or corrupted image.") from exc

class Detector:
    def __init__(self, path=MODEL_PATH):
        self.path = path
        self.model = None
        self.lock = threading.Lock()

    def load(self):
        # Only load developer-supplied, trusted checkpoint; never accept user weights.
        if self.model is None:
            if not self.path.is_file():
                raise FileNotFoundError("Model checkpoint is missing.")
            import torch
            from ultralytics import YOLO
            torch.set_num_threads(1)
            model = YOLO(str(self.path))
            actual = [model.names[i] for i in range(len(model.names))]
            if actual != CLASSES:
                raise RuntimeError("Model classes do not match configuration.")
            self.model = model
        return self.model

    def predict(self, image, confidence=0.25, iou=0.45):
        if not (0.05 <= confidence <= 0.95 and 0.1 <= iou <= 0.9):
            raise ValueError("Invalid confidence or IoU.")
        with self.lock:
            model = self.load()
            start = time.perf_counter()
            result = model.predict(image, imgsz=IMAGE_SIZE, device=DEVICE,
                                   conf=confidence, iou=iou, max_det=100,
                                   verbose=False)[0]
            elapsed = (time.perf_counter() - start) * 1000
            detections = []
            for xyxy, score, cls in zip(result.boxes.xyxy.cpu().tolist(),
                                        result.boxes.conf.cpu().tolist(),
                                        result.boxes.cls.cpu().tolist()):
                cid = int(cls)
                detections.append({"class_id": cid, "label": CLASSES[cid],
                                   "confidence": round(float(score), 4),
                                   "bbox": [round(float(v), 2) for v in xyxy]})
        counts = Counter(d["label"] for d in detections)
        return {"width": image.width, "height": image.height, "detections": detections,
                "counts": {name: counts[name] for name in CLASSES},
                "total": len(detections), "inference_ms": round(elapsed, 2),
                "confidence_threshold": confidence, "iou_threshold": iou,
                "model": MODEL_NAME, "model_version": MODEL_VERSION}

def annotate(image, detections):
    output = image.copy()
    draw = ImageDraw.Draw(output)
    for det in detections:
        x1,y1,x2,y2 = det["bbox"]
        color = COLORS[det["class_id"]]
        draw.rectangle((x1,y1,x2,y2), outline=color, width=max(2, image.width//300))
        label = f'{det["label"]} {det["confidence"]:.0%}'
        x, y = max(0,x1), max(0,y1-15)
        bounds = draw.textbbox((x,y),label)
        draw.rectangle(bounds,fill=color)
        draw.text((x,y),label,fill="black")
    return output

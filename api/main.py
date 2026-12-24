"""FastAPI service. Uploads are processed in memory and never persisted."""
import hmac
import logging
import json
import io
import base64
from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException
from fastapi.concurrency import run_in_threadpool
from src.settings import ROOT, MODEL_PATH, MAX_UPLOAD, CLASSES, API_KEY, MODEL_NAME, MODEL_VERSION, MODEL_METADATA
from src.inference import Detector, decode_image, annotate

app = FastAPI(title="RoadVision AI API", version=MODEL_VERSION,
              description="Prototype road damage detection; not an engineering inspection.")
detector = Detector()
log = logging.getLogger(__name__)

@app.get("/")
def root():
    return {"service":"RoadVision AI","docs":"/docs","health":"/health"}

@app.get("/health")
def health():
    if not MODEL_PATH.is_file():
        raise HTTPException(503, "Checkpoint missing")
    return {"status":"ok","checkpoint_present":True,"model_loaded":detector.model is not None}

@app.get("/model")
def model_info():
    return {"model":MODEL_NAME,"version":MODEL_VERSION,"status":MODEL_METADATA["status"],"classes":CLASSES,
            "metadata":MODEL_METADATA,
            "validation":json.loads((ROOT/"results/validation_metrics.json").read_text()),
            "test":json.loads((ROOT/"results/metrics.json").read_text())}

def run_prediction(payload, confidence, iou):
    image = decode_image(payload)
    result = detector.predict(image, confidence, iou)
    # Resize rendered preview to keep API response bounded; bbox coordinates remain original.
    preview = annotate(image, result["detections"])
    preview.thumbnail((1600,1600))
    buffer = io.BytesIO()
    preview.save(buffer,format="JPEG",quality=85)
    result["annotated_image_base64"] = base64.b64encode(buffer.getvalue()).decode("ascii")
    return result

@app.post("/predict")
async def predict(file: UploadFile = File(...),
                  confidence: float = Form(0.25, ge=0.05, le=0.95),
                  iou: float = Form(0.45, ge=0.1, le=0.9),
                  x_api_key: str | None = Header(default=None)):
    try:
        if API_KEY and not hmac.compare_digest((x_api_key or "").encode(), API_KEY.encode()):
            raise HTTPException(401, "Invalid API key")
        if file.content_type not in {"image/jpeg","image/png","image/webp","application/octet-stream"}:
            raise HTTPException(415,"Unsupported image type")
        payload = await file.read(MAX_UPLOAD + 1)
        if len(payload) > MAX_UPLOAD:
            raise HTTPException(413,"File exceeds 8 MiB")
        try:
            return await run_in_threadpool(run_prediction, payload, confidence, iou)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception:
            log.exception("Inference failed")
            raise HTTPException(503, "Inference unavailable. Check server logs.")
    finally:
        await file.close()

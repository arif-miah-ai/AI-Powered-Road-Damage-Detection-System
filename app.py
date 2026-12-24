"""Streamlit frontend: lightweight API client, no PyTorch needed."""
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import requests
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="RoadVision AI", page_icon="🛣️", layout="wide")
ROOT = Path(__file__).resolve().parent
METRICS = json.loads((ROOT/"results/metrics.json").read_text())
VALIDATION = json.loads((ROOT/"results/validation_metrics.json").read_text())
META = json.loads((ROOT/"model_metadata.json").read_text())

def setting(key, default):
    try:
        return st.secrets.get(key, os.getenv(key, default))
    except (FileNotFoundError, KeyError):
        return os.getenv(key, default)

API_URL = str(setting("ROADVISION_API_URL","http://127.0.0.1:8000")).rstrip("/")
API_KEY = str(setting("ROADVISION_API_KEY",""))
st.markdown("""
<style>
.block-container{max-width:1200px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stMetric"]{border:1px solid #94a3b844;border-radius:12px;padding:14px}
h1{letter-spacing:-.045em}
</style>
""",unsafe_allow_html=True)
st.title("RoadVision AI")
st.caption(f'Road damage detection • {META["model"]} • {META["dataset"]} • {META["version"]}')
if META["status"] == "beta":
    st.info(f'Beta model: {META["epochs_completed"]}/{META["epochs_requested"]} training epochs completed; best checkpoint epoch {META["checkpoint_epoch"]}. Final test evaluation pending.')
st.sidebar.header("Detection settings")
confidence = st.sidebar.slider("Confidence threshold",0.05,0.95,0.25,0.05)
iou = st.sidebar.slider("NMS IoU threshold",0.1,0.9,0.45,0.05)
st.sidebar.caption("Lower confidence may detect more damage but increase false positives.")
if st.sidebar.button("Check API"):
    try:
        response = requests.get(API_URL+"/health",timeout=15)
        response.raise_for_status()
        st.sidebar.success("API reachable")
    except requests.RequestException:
        st.sidebar.error("API unreachable. Verify backend or wake the hosted service.")
st.sidebar.caption("Prototype, not a certified road inspection tool.")
inspect, performance, data_tab, gallery, about = st.tabs(["Inspect road","Model performance","Dataset","Examples","About"])
with inspect:
    st.subheader("Image inspection")
    uploaded = st.file_uploader("Upload JPEG, PNG or WebP (up to 8 MiB)",type=["jpg","jpeg","png","webp"])
    if uploaded:
        blob = uploaded.getvalue()
        if len(blob)>8*1024*1024:
            st.error("Image exceeds 8 MiB.")
        else:
            try:
                with Image.open(io.BytesIO(blob)) as im:
                    if im.width*im.height>12_000_000:
                        raise ValueError("Image exceeds 12 megapixels")
                    original = ImageOps.exif_transpose(im).convert("RGB")
                    original.thumbnail((1600,1600))
            except (OSError,ValueError,Image.DecompressionBombError) as exc:
                st.error(f"Invalid image: {exc}")
                st.stop()
            signature = (hashlib.sha256(blob).hexdigest(),confidence,iou)
            if st.button("Analyze image",type="primary",use_container_width=True):
                st.session_state.pop("result",None)
                try:
                    with st.spinner("Analyzing image… A cold backend may take a minute."):
                        headers = {"X-API-Key": API_KEY} if API_KEY else {}
                        response = requests.post(API_URL+"/predict",
                            files={"file":(uploaded.name,blob,uploaded.type or "application/octet-stream")},
                            data={"confidence":confidence,"iou":iou},headers=headers,timeout=(15,150))
                        if response.status_code>=400:
                            st.error(f"API returned HTTP {response.status_code}. Check backend settings or logs.")
                        else:
                            st.session_state.result=(signature,response.json())
                except (requests.RequestException,ValueError):
                    st.error("Unable to reach or decode API response. Verify the backend and retry.")
            saved = st.session_state.get("result")
            result = saved[1] if saved and saved[0]==signature else None
            c1,c2 = st.columns(2)
            c1.markdown("**Original image**")
            c1.image(original,use_container_width=True)
            with c2:
                st.markdown("**Detected damage**")
                if result:
                    annotated = base64.b64decode(result["annotated_image_base64"])
                    st.image(annotated,use_container_width=True)
                    st.download_button("Download annotated image",annotated,"roadvision_prediction.jpg","image/jpeg")
                else:
                    st.info("Run analysis to view the annotated image.")
            if result:
                a,b,c=st.columns(3)
                a.metric("Detected objects",result["total"])
                b.metric("Model inference",f'{result["inference_ms"]:.0f} ms')
                c.metric("Confidence threshold",f'{confidence:.0%}')
                if not result["total"]:
                    st.warning("No damage detected at this threshold. This does not establish that the road is safe.")
                st.bar_chart([{"class": k, "detections": v} for k,v in result["counts"].items()],x="class",y="detections")
                st.dataframe(result["detections"],use_container_width=True,hide_index=True)
                export = {k:v for k,v in result.items() if k!="annotated_image_base64"}
                st.download_button("Download JSON report",json.dumps(export,indent=2),"roadvision_report.json","application/json")
    else:
        st.info("Choose an image to begin.")
        st.markdown("**Supported damage types**")
        columns=st.columns(4)
        for col,label,code in zip(columns,["Longitudinal crack","Transverse crack","Alligator crack","Pothole"],["D00","D10","D20","D40"]):
            col.markdown(f"**{label}**")
            col.caption(code)
with performance:
    st.subheader("Validation performance")
    st.caption(f'{VALIDATION["validation_images"]:,} validation images · {META["model"]} · checkpoint epoch {VALIDATION["epoch"]}')
    labels = {"precision":"Precision","recall":"Recall","mAP50":"mAP@50","mAP50_95":"mAP@50–95"}
    for col,(k,label) in zip(st.columns(4),labels.items()):
        col.metric(label,f"{VALIDATION[k]:.2%}")
    st.subheader("Training progress")
    with (ROOT/"results/train_results.csv").open() as f:
        history = list(csv.DictReader(f))
    series = [{"Epoch":int(row["epoch"]),"mAP50 (%)":float(row["metrics/mAP50(B)"])*100,
               "mAP50–95 (%)":float(row["metrics/mAP50-95(B)"])*100} for row in history]
    st.line_chart(series,x="Epoch",y=["mAP50 (%)","mAP50–95 (%)"])
    st.caption("Metrics shown are validation results, not held-out test results.")
    st.subheader("Held-out test evaluation")
    if METRICS.get("status") == "pending":
        st.warning(f'Pending: {METRICS["planned_test_images"]:,} reserved test images have not been evaluated yet.')
    else:
        st.caption(f'{METRICS["test_images"]:,} test images')
        for col,(k,label) in zip(st.columns(4),labels.items()):
            col.metric(label,f"{METRICS[k]:.2%}")
    st.download_button("Download validation metrics",json.dumps(VALIDATION,indent=2),"validation_metrics.json","application/json")
with data_tab:
    st.subheader("Dataset and split")
    with (ROOT/"results/split_statistics.csv").open() as f:
        rows=list(csv.DictReader(f))
    split_rows=[{"Split":r["split"],"Images":int(r["images"])} for r in rows]
    for c,r in zip(st.columns(3),split_rows):
        c.metric(r["Split"].title(),f'{r["Images"]:,}')
    st.caption(f'{sum(r["Images"] for r in split_rows):,} usable images · {META["dataset"]}')
    st.bar_chart(split_rows,x="Split",y="Images")
    with (ROOT/"results/country_statistics.csv").open() as f:
        countries=[{"Country":r["country"],"Split":r["split"],"Images":int(r["images"])} for r in csv.DictReader(f)]
    st.dataframe(countries,use_container_width=True,hide_index=True)
    st.caption("The split manifest contains distinct image hashes. Near-duplicate road frames may still occur.")
with gallery:
    st.subheader("Prediction examples")
    st.caption("Use the Inspect road tab to produce live beta predictions. Only verified, redistributable V2 examples should be added here.")
    pics=sorted((ROOT/"assets").glob("prediction_*.jpg"))
    if not pics:
        st.info("No saved V2 prediction examples are bundled.")
    for start in range(0,len(pics),3):
        for col,p in zip(st.columns(3),pics[start:start+3]):
            col.image(str(p),caption=p.stem.replace("_"," ").title(),use_container_width=True)
with about:
    st.subheader("Project overview")
    st.write("RoadVision AI detects longitudinal, transverse and alligator cracks and potholes. This dashboard sends uploaded images to a FastAPI service for inference. Only upload images you are permitted to share.")
    st.write(f'Dataset: {META["dataset"]}. Model: {META["model"]}. Author: Arif Miah.')
    st.markdown("[Dataset and citation](https://github.com/sekilab/RoadDamageDetector) · [Dataset paper](https://arxiv.org/abs/2209.08538)")
    st.write("This is a portfolio prototype. Bounding boxes do not measure damage depth or severity; results must not be relied on for road safety decisions. Bangladesh performance has not been established.")

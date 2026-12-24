# RoadVision AI V2 (Beta)

End-to-end road damage detection portfolio prototype by **Arif Miah**.
YOLO11s + FastAPI + Streamlit, with Colab training and CPU inference.

**Release: v2.0.0-beta.1.** Training paused at 28/100 epochs; inference uses the best validation checkpoint at epoch 27. Held-out test results and final model are pending. Not a certified road inspection system.

## Prediction gallery

Annotated inference examples from the RoadVision AI V2 beta application. The input scenes are AI-generated synthetic demonstration images, not held-out test dataset photos.

| Pothole (D40) | Transverse crack (D10) |
| --- | --- |
| <a href="assets/prediction_1.jpg"><img src="assets/prediction_1.jpg" alt="Pothole demo prediction" width="280"></a> | <a href="assets/prediction_2.jpg"><img src="assets/prediction_2.jpg" alt="Transverse crack demo prediction" width="280"></a> |
| **Longitudinal crack (D00)** | **Alligator crack (D20)** |
| <a href="assets/prediction_3.jpg"><img src="assets/prediction_3.jpg" alt="Longitudinal crack demo prediction" width="280"></a> | <a href="assets/prediction_5.jpg"><img src="assets/prediction_5.jpg" alt="Alligator crack demo prediction" width="280"></a> |

### Mixed road damage

<p align="center">
  <a href="assets/prediction_4.jpg"><img src="assets/prediction_4.jpg" alt="Mixed road damage demo prediction" width="420"></a>
</p>

Click any image for the full-size output. These examples demonstrate the application's bounding-box visualization workflow. They do not establish real-world accuracy or replace independent test evaluation.

## Current model and dataset

| Item | Value |
|---|---|
| Architecture | YOLO11s |
| Dataset | RDD2022 Japan + Czech |
| Train / Validation / Reserved test | 8,053 / 1,736 / 1,734 |
| Resolution | 640 |
| Best validation epoch | 27 |

| Metric | Validation, epoch 27 |
|---|---:|
| Precision | 52.07% |
| Recall | 46.96% |
| mAP@50 | 46.68% |
| mAP@50–95 | 20.23% |

These values come from the supplied Colab training log; not an independent test evaluation. The supplied best.pt bytes are unchanged. The ZIP includes no raw dataset, V1 plots, or V1 predictions. Test evaluation is explicitly pending. See results/ and model_metadata.json. Performance on Bangladesh roads is not established.

Supported classes: longitudinal crack (D00), transverse crack (D10), alligator crack (D20), pothole (D40).

## Architecture

The application separates cloud model training from lightweight CPU inference and the user-facing dashboard.

```mermaid
flowchart TD
    subgraph TRAIN["Model training - Google Colab"]
        direction TB
        A["RDD2022: Japan + Czech"] --> B["Preprocess and split dataset"]
        B --> C["YOLO11s training and validation"]
        C --> D["Google Drive: best.pt and last.pt"]
    end
    D -->|"best.pt for inference"| G["GitHub: source code and model"]
    G -.-> API
    G -.-> UI
    subgraph APP["Inference application"]
        direction TB
        U["User uploads road image"] --> UI["Streamlit dashboard"]
        UI -->|"HTTP POST /predict"| API["FastAPI backend"]
        API --> M["YOLO11s CPU inference"]
        M --> R["Bounding boxes, labels and confidence"]
        R -->|"JSON and annotated image"| UI
    end
    classDef data fill:#e8f1ff,stroke:#3974c8,color:#152d4b
    classDef model fill:#e5f7ed,stroke:#32965b,color:#153b28
    classDef serving fill:#fff3df,stroke:#b9771f,color:#573807
    class A,B,G data
    class C,D,M model
    class U,UI,API,R serving
```

**Current:** Colab-trained beta checkpoint and local FastAPI/Streamlit inference. **Planned deployment:** FastAPI on Render and Streamlit on Community Cloud, using this GitHub repository.

## Windows local run

Open Anaconda Prompt in the extracted roadvision-ai folder. Reuse your existing roadvision-ai environment, or create Python 3.11 and install the requirements:

```bat
conda activate roadvision-ai
python -m pip install -r requirements-api.txt
python -m pip install -r requirements.txt
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In a second prompt in the same folder:
```bat
conda activate roadvision-ai
python -m streamlit run app.py
```

Visit http://localhost:8501 and upload a road photo. Test the real checkpoint via
`python -m scripts.smoke_test "C:\path\to\road.png"`.
Use one worker and avoid --reload on low-memory laptops.

## API

- GET / — overview
- GET /health — checkpoint presence (not proof of successful inference)
- GET /model — current model version, classes, validation metrics and test status
- POST /predict — multipart image, confidence, iou; returns boxes, class counts, model ID and annotated preview
- Optional X-API-Key on prediction. Images are not intentionally persisted, though the framework may spool uploads temporarily. This demo has no external rate limiter.

## GitHub

Before publishing, review the Ultralytics AGPL-3.0 obligations and dataset license/redistribution conditions; obtain any needed permissions and choose the compatible project license. No arbitrary .pt files, private credentials, raw data, or last.pt training backup should be committed. See the license notes below. If a repository is already connected, use its current remote and do not overwrite history.

```bat
git init
git add .
git status
git commit -m "Release RoadVision AI V2 beta checkpoint"
git branch -M main
git remote add origin https://github.com/arif-miah-ai/roadvision-ai.git
git push -u origin main
```

For an existing nonempty repository, clone or pull it and copy the beta files into the checked-out repository; retain history and remove stale V1 artifacts from the active branch. Do not force push. CI runs mocked API contract and artifact tests.

## Render (Docker)

Create a Web Service from the GitHub repository, Language Docker, branch main, Dockerfile path ./Dockerfile, health check /health. Use CPU and one worker. Generate an API key locally:
```bat
python -c "import secrets; print(secrets.token_urlsafe(32))"
```
Set ROADVISION_DEVICE=cpu and ROADVISION_API_KEY to the secret in Render environment variables. Never put the key in Git. Docker builds on Render; no local Docker installation required. A free service has limited RAM and cold starts; actual model inference may exceed its resources, even when /health is OK. Test /model and a real /predict request. If OOM, consider a compatible smaller deployment or a larger instance after checking cost.

## Streamlit Community Cloud

Deploy from the same repository, main branch, app.py. Use Python 3.11 if selectable. Add these values in Advanced settings / Secrets:
```toml
ROADVISION_API_URL = "https://YOUR-SERVICE.onrender.com"
ROADVISION_API_KEY = "YOUR_RENDER_SECRET"
```
Use the real Render URL and matching secret. Local inference packages are not installed by the frontend requirements.txt. Wake the API and test upload & annotated output. Add live URL to GitHub only after it works.

## Upgrade to final V2

Resume the original Colab run from last.pt (not bundled), keep the dataset revision/manifest, and complete training and final test evaluation. Update models/best.pt, metadata files, training history, validation and test metrics, split/country stats if changed, UI captions and tests together. Do not use this beta's validation results as final test results. Change status and version after evaluation, rerun tests and redeploy.

## Attribution and licensing

RDD2022: https://github.com/sekilab/RoadDamageDetector — https://arxiv.org/abs/2209.08538.
Training source and pinned dataset metadata are included. Review dataset terms before redistribution.
Ultralytics license: https://www.ultralytics.com/license — AGPL-3.0 obligations or Enterprise license may apply to the model/application and client deployments. The package does not make a license grant on your behalf. Confirm a compatible source-code license before public release or offering proprietary delivery.

Use this as an honest prototype example, not a promise of certified accuracy, road safety, or production reliability.

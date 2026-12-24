# RoadVision AI V2 (Beta)

<p align="center">
  <strong>AI-Powered Road Damage Detection System</strong><br>
  YOLO11s · FastAPI · Streamlit · Docker · Google Colab
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/YOLO11s-Computer%20Vision-6B46C1" alt="YOLO11s">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Docker-Deployment-2496ED?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/Release-v2.0.0--beta.1-E5A000" alt="Beta release">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#demo-and-api">Demo & API</a> ·
  <a href="#application-interface">Screenshots</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#current-model-and-dataset">Model & Dataset</a> ·
  <a href="#prediction-gallery">Predictions</a> ·
  <a href="#windows-local-run">Setup</a> ·
  <a href="#developer-and-contact">Contact</a>
</p>

## Overview

**RoadVision AI** is an end-to-end computer vision portfolio prototype by **Arif Miah**. The system detects four types of road damage in images and presents annotated results, confidence scores, class counts, and downloadable reports through a Streamlit dashboard backed by a FastAPI inference service.

- Four damage classes: longitudinal crack, transverse crack, alligator crack, and pothole.
- Upload an image, adjust confidence and IoU thresholds, and review the original and annotated views.
- CPU inference with YOLO11s, a REST API, Swagger/OpenAPI documentation, and optional API key protection.
- Colab training, checkpoint recovery, versioned artifacts, and automated API/metadata tests.

> **Development status:** V2 beta uses the best validation checkpoint from epoch 27; 28 of 100 training epochs were completed. Final held-out test evaluation is pending. This is a demonstration prototype, not a certified road inspection system.

## Demo and API

| Resource | Access | Status |
| --- | --- | --- |
| Streamlit dashboard | [Live app](https://roadvision-ai-arif.streamlit.app/) | Public UI running; API reachable |
| FastAPI Swagger UI | [Live API documentation](https://roadvision-ai-api-tlkn.onrender.com/docs) | Public Swagger UI verified |
| Render-hosted API | [Health endpoint](https://roadvision-ai-api-tlkn.onrender.com/health) | Free CPU service; checkpoint present |
| GitHub source code | [Project repository](https://github.com/arif-miah-ai/AI-Powered-Road-Damage-Detection-System) | Available |

Free hosting may have cold starts and limited memory. The public UI and API health check were verified; hosted image prediction still needs a smoke test. Local inference has been demonstrated.

## Application interface

Actual screenshots of the locally developed V2 beta application. Click each image to open the full-sized screenshot.

### Road damage inspection dashboard

<p align="center">
  <a href="assets/deshboard.png"><img src="assets/deshboard.png" width="690" alt="RoadVision AI Streamlit inspection dashboard"></a>
</p>

### Model, dataset and project information

| Model performance | Dataset overview |
| --- | --- |
| <a href="assets/model_performance.png"><img src="assets/model_performance.png" width="340" alt="Model performance dashboard"></a> | <a href="assets/dataset.png"><img src="assets/dataset.png" width="340" alt="RDD2022 Japan and Czech dataset dashboard"></a> |
| **Project information** | **Interactive FastAPI Swagger UI** |
| <a href="assets/about.png"><img src="assets/about.png" width="340" alt="RoadVision AI about section"></a> | <a href="assets/swagger_ui.png"><img src="assets/swagger_ui.png" width="340" alt="RoadVision AI Swagger API documentation"></a> |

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

**Current:** Colab-trained beta checkpoint; local inference demonstrated. FastAPI is hosted on Render and the Streamlit dashboard on Community Cloud, using this GitHub repository. The hosted health check is verified; cloud inference smoke testing remains pending.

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

## Windows local run

<details>
<summary><strong>Expand local installation, testing and run commands</strong></summary>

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


</details>

## API

- GET / — overview
- GET /health — checkpoint presence (not proof of successful inference)
- GET /model — current model version, classes, validation metrics and test status
- POST /predict — multipart image, confidence, iou; returns boxes, class counts, model ID and annotated preview
- Optional X-API-Key on prediction. Images are not intentionally persisted, though the framework may spool uploads temporarily. This demo has no external rate limiter.

## Cloud deployment and GitHub

<details>
<summary><strong>Expand GitHub, Render and Streamlit deployment notes</strong></summary>

## GitHub

Before publishing, review the Ultralytics AGPL-3.0 obligations and dataset license/redistribution conditions; obtain any needed permissions and choose the compatible project license. No arbitrary .pt files, private credentials, raw data, or last.pt training backup should be committed. See the license notes below. If a repository is already connected, use its current remote and do not overwrite history.

```bat
git init
git add .
git status
git commit -m "Release RoadVision AI V2 beta checkpoint"
git branch -M main
git remote add origin https://github.com/arif-miah-ai/AI-Powered-Road-Damage-Detection-System.git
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


</details>

## Upgrade to final V2

Resume the original Colab run from last.pt (not bundled), keep the dataset revision/manifest, and complete training and final test evaluation. Update models/best.pt, metadata files, training history, validation and test metrics, split/country stats if changed, UI captions and tests together. Do not use this beta's validation results as final test results. Change status and version after evaluation, rerun tests and redeploy.

## Attribution and licensing

RDD2022: https://github.com/sekilab/RoadDamageDetector — https://arxiv.org/abs/2209.08538.
Training source and pinned dataset metadata are included. Review dataset terms before redistribution.
Ultralytics license: https://www.ultralytics.com/license — AGPL-3.0 obligations or Enterprise license may apply to the model/application and client deployments. The package does not make a license grant on your behalf. Confirm a compatible source-code license before public release or offering proprietary delivery.

Use this as an honest prototype example, not a promise of certified accuracy, road safety, or production reliability.

## Developer and contact

**Arif Miah** — AI Engineering and Computer Vision portfolio.

| Platform | Contact |
| --- | --- |
| GitHub | [arif-miah-ai](https://github.com/arif-miah-ai) |
| LinkedIn | [Arif Miah](https://www.linkedin.com/in/arif-miahai/) |
| Kaggle | [miadul](https://www.kaggle.com/miadul) |
| Email | [arifmiahaiengineer@gmail.com](mailto:arifmiahaiengineer@gmail.com) |

[Back to top](#roadvision-ai-v2-beta)


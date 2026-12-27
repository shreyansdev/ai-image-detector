# AI Image Detector

A high-performance, production-ready full-stack web application powered by a dual-engine PyTorch model system (**EfficientNet-B0** & **ForensicNet**) to identify and classify images as Real or AI-Generated with single-digit millisecond latency.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-ai--image--detector--304.pages.dev-00f0ff?style=flat&logo=cloudflare&logoColor=white)](https://ai-image-detector-304.pages.dev)
[![CI Test & Build Suite](https://github.com/shreyansdev/ai-image-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/shreyansdev/ai-image-detector/actions/workflows/ci.yml)
![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![PyTorch Version](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)
![FastAPI Version](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)
![React Version](https://img.shields.io/badge/React-19.0%2B-20232a.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Interface Preview

| Landing Page | Forensic Scanner |
| :---: | :---: |
| ![Landing Page](screenshots/01_home_page.png) | ![Detector Scanner](screenshots/02_detector_page.png) |

| AI-Generated Detection Result | Real Image Verification Result |
| :---: | :---: |
| ![AI Result](screenshots/06_result_efficientnet_ai_generated.png) | ![Real Result](screenshots/07_result_efficientnet_real.png) |

---

## Overview

The rapid advancement of deep generative synthesis (Midjourney, DALL-E, Stable Diffusion) makes distinguishing authentic photography from synthetic imagery increasingly critical. This project provides an end-to-end, local-first forensic detection system combining:

* **Dual-Engine PyTorch Model Serving:**
  * **EfficientNet-B0 (`_v2data`, default)**: Fine-tuned CNN trained on the deduplicated, augmentation-hardened v2 dataset split (**96.80% leak-free fair test Accuracy**, **0.9946 AUC-ROC**, **~3.69 ms GPU latency**).
  * **ForensicNet (`_v2data`)**: Custom tri-stream forensic CNN fusing Bayar constrained noise residuals, 2D FFT frequency-domain features, and spatial RGB features (**93.45% leak-free fair test Accuracy**, **0.9822 AUC-ROC**, **~1.77 ms GPU latency**).
* **High-Throughput Vectorized Batch Inference:** Supports up to 10 images concurrently, stacking valid tensors into a single GPU/CPU matrix operation.
* **Production & Rollback Weights:** Serving `best_efficientnet_b0_v2data.pth` (default) and `best_forensicnet_v2data.pth` from `backend/ml/model_weights/` with legacy `best_efficientnet_b0.pth` and `best_forensicnet.pth` retained on disk for rollback. *(Note: `*.pth` is gitignored except the two legacy files; see deployment note before pushing to Render.)*
* **Cyberforensic React 19 Frontend:** Stark ink-and-canvas aesthetic with neon cyber accents, real-time diagnostic terminal simulator, interactive 3D particle canvas (Three.js), and zero user-data retention.
* **Hardened Enterprise Backend:** FastAPI REST service with binary magic-byte verification, proxy-aware sliding-window rate limiting, HSTS security headers, and immutable static asset caching.

---

## Tech Stack

| Component | Technologies |
| :--- | :--- |
| **Frontend** | React 19, TypeScript, Vite 8, Tailwind CSS v4, Three.js, Lucide Icons |
| **Backend** | FastAPI, Uvicorn, Pydantic v2, Python-dotenv, Aiofiles |
| **Inference & ML** | PyTorch, torchvision, NumPy, Pillow, Scikit-learn, SciPy |
| **Deployment** | Docker (Multi-stage build, non-root user), Docker Compose, GitHub Actions |

---

## Model Benchmarks & Diagnostic Plots

Trained on the merged ~238,326-image dataset (~154,817 unique training images after exact SHA-256 deduplication in `split_manifest_v1.csv`, balanced ~50/50 across sources and classes with training-only robustness augmentations) from:
* [Kaggle: AI-Generated vs Real Images Dataset (Tristan Zhang)](https://www.kaggle.com/datasets/tristanzhang32/ai-generated-images-vs-real-images)
* [Kaggle: Deepfake and Real Images Dataset (Manjil Karki)](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images)

### Data Leak Fix
Auditing the original `seed=42` random split revealed **7,914 / 35,750 (22.14%)** leaked test images matching an exact SHA-256 or verified near-duplicate (`dHash <= 3` and `pHash <= 10`) in train/val (**27.57%** inside `datasetB`). We built a leak-free group split (`split_manifest_v1.csv`, 0 cross-split leaks) and evaluated old vs `_v2data` models on the strict intersection **`fair_test_list_v1.csv`** (**4,215 images**: `1,107 datasetA`, `3,108 datasetB`, unseen by both old and new models).

### Leak-Free Fair Test Results (`fair_test_list_v1.csv`, n = 4,215)

Live values for the served `_v2data` models are loaded directly by `GET /api/v1/models` from `backend/ml/evaluation_results_v2data.json` and `backend/ml/evaluation_results_forensicnet_v2data.json`:

| Metric | EfficientNet-B0 (`_v2data`, default) | ForensicNet (`_v2data`) | Old EfficientNet-B0 *(legacy)* | Old ForensicNet *(legacy)* |
| :--- | :---: | :---: | :---: | :---: |
| **Clean Accuracy** | **96.80%** | 93.45% | 97.86% | 95.26% |
| **Clean AUC-ROC** | **0.9946** | 0.9822 | 0.9981 | 0.9916 |
| **Clean FPR / FNR** | 3.24% / 3.18% | 7.30% / 6.04% | **2.06% / 2.19%** | 4.65% / 4.81% |
| **JPEG 50–70 Accuracy (seed=42)** | **96.58%** | 93.31% | 97.27% | 94.52% |
| **Downscale ½ & Back Accuracy** | **96.47%** | 92.79% | 89.58% *(FNR 16.29%)* | 92.57% *(FNR 9.46%)* |
| **Parameter Count** | 4.66M | 1.05M | 4.66M | 1.05M |
| **GPU Inference Latency** | ~3.69 ms / image | ~1.77 ms / image | ~3.78 ms | ~1.70 ms |

*(Per-model preprocessing via `backend/ml/preprocessing.py`: EfficientNet-B0 uses `Resize(256)` + `CenterCrop(224)`; ForensicNet uses `Resize(240)` + `CenterCrop(224)`. Note: legacy `97.82%` / `96.08%` headline figures came from the leaked old test split.)*

### Final Held-Out Wild Evaluation (`threshold = 0.5`, One-Shot, 95% Wilson CI)

Evaluated once on real phone photos (`wild_final` n=13, combined n=26) and real-world AI-generated images (`fake_final` n=25, combined n=50):

| Model | Real FP (`final`, n=13) | Real FP (**Combined**, n=26) | Fake FN (`final`, n=25) | Fake FN (**Combined**, n=50) | Combined Acc (n=76) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EfficientNet-B0 (`_v2data`)** | **0/13 (0.0%)** `[0.0–22.8%]` | **1/26 (3.9%)** `[0.7–18.9%]` · ≥80%: `0` | 2/25 (8.0%) `[2.2–25.0%]` | 5/50 (10.0%) `[4.3–21.4%]` | **92.11%** |
| **ForensicNet (`_v2data`)** | 1/13 (7.7%) `[1.4–33.3%]` | 2/26 (7.7%) `[2.1–24.1%]` · ≥80%: `0` | **1/25 (4.0%)** `[0.7–19.5%]` | **3/50 (6.0%)** `[2.1–16.2%]` | **93.42%** |
| Old EfficientNet-B0 *(before)* | 2/13 (15.4%) `[4.3–42.2%]` | 5/26 (19.2%) `[8.5–37.9%]` · ≥80%: `2` | 1/25 (4.0%) `[0.7–19.5%]` | 3/50 (6.0%) `[2.1–16.2%]` | 89.47% |
| Old ForensicNet *(before)* | 2/13 (15.4%) `[4.3–42.2%]` | 3/26 (11.5%) `[4.0–29.0%]` · ≥80%: `1` | 2/25 (8.0%) `[2.2–25.0%]` | 7/50 (14.0%) `[7.0–26.2%]` | 86.84% |

### Known Trade-Offs (Where `_v2data` Models Are Worse)
* **Clean & JPEG 50–70 in-domain test:** Both `_v2data` models score lower than the old models on clean `fair_test_list_v1.csv` (EfficientNet `-1.06 pp`, ForensicNet `-1.81 pp`; on `datasetA` clean, EfficientNet dropped `96.66% → 94.31%` and ForensicNet `89.61% → 88.53%`) and on JPEG 50–70 (`-0.69 pp` / `-1.21 pp`). Heavy augmentations remove PNG/Q75 shortcuts and reduce scratch-model capacity on sharp images.
* **ForensicNet (`_v2data`) FPR on clean/degraded test:** Higher than old ForensicNet across clean (`7.30% vs 4.65%`), JPEG 50–70 (`6.42% vs 4.36%`), and downscale (`6.77% vs 4.42%`).
* **EfficientNet-B0 (`_v2data`) wild fake misses:** Missed `5/50` (`10.0%`) vs old EfficientNet's `3/50` (`6.0%`), trading slightly lower fake recall for eliminating high-confidence phone false positives (`5/26 → 1/26`, `≥80%`: `2 → 0`).
* **General caveat:** Results are estimates and can be wrong, especially on edited, heavily compressed, or unfamiliar images. Confidence intervals on the wild sets (`n=26` real, `n=50` fake) remain wide.

### Legacy Diagnostic Plots (Old Models)

| EfficientNet-B0 (old) | ForensicNet (old) |
| :---: | :---: |
| ![EfficientNet Confusion Matrix](backend/ml/confusion_matrix.png) | ![ForensicNet Confusion Matrix](backend/ml/confusion_matrix_forensicnet.png) |
| ![EfficientNet ROC Curve](backend/ml/roc_curve.png) | ![ForensicNet ROC Curve](backend/ml/roc_curve_forensicnet.png) |

---

## Quickstart Guide

You can run the entire application using Docker, the all-in-one local runner, or standalone development servers.

### Method 1: Docker Compose (Recommended for Production)

```bash
# Clone the repository
git clone https://github.com/shreyansdev/ai-image-detector.git
cd ai-image-detector

# Build and start the containerized service
docker compose up --build
```
Open [http://localhost:8000](http://localhost:8000) in your browser. The container runs with dropped privileges as a dedicated non-root `appuser`.

---

### Method 2: All-in-One Local Runner (`run.py`)

The included [`run.py`](run.py) script automatically compiles frontend assets (if missing), validates dependencies, configures proxy flags, and launches the unified server on a single port:

```bash
# Set up Python virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run all-in-one application
python run.py
```
Open [http://localhost:8000](http://localhost:8000).

---

### Method 3: Manual Developer Setup (Decoupled Vite + Uvicorn)

#### 1. Backend Server
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Launch FastAPI development server with hot-reload
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

#### 2. Frontend Server
In a separate terminal:
```bash
cd frontend
npm install
npm run dev
```
Open [http://localhost:5173](http://localhost:5173). The Vite frontend connects to the backend on port `8000`.

---

## REST API Reference

Interactive OpenAPI documentation is available at `http://localhost:8000/docs`.

### 1. Health Status
* **Endpoint:** `GET /health`
* **Response:**
  ```json
  {
    "status": "operational",
    "model_loaded": true,
    "models": {
      "efficientnet": true,
      "forensicnet": true
    },
    "device": "cuda"
  }
  ```

### 2. Available Models Metadata
* **Endpoint:** `GET /api/v1/models`
* **Response:** Returns benchmark metrics, dynamic parameter counts, and availability flags for both engines.

### 3. Single Image Classification
* **Endpoint:** `POST /api/v1/predict`
* **Content-Type:** `multipart/form-data`
* **Body:**
  * `image`: Binary image file (`.jpg`, `.jpeg`, `.png`, `.webp`, max 10MB)
  * `model`: Optional (`efficientnet` or `forensicnet`, default `efficientnet`)
* **Response:**
  ```json
  {
    "label": "AI Generated",
    "confidence": 0.9854,
    "inference_time_ms": 3.71,
    "model_used": "efficientnet",
    "model_display_name": "EfficientNet-B0"
  }
  ```

### 4. Vectorized Batch Classification
* **Endpoint:** `POST /api/v1/predict/batch`
* **Content-Type:** `multipart/form-data`
* **Body:**
  * `images`: Multiple image files (up to 10 per request)
  * `model`: Optional (`efficientnet` or `forensicnet`)
* **Response:** Returns an itemized list of prediction results or per-item validation errors.

---

## Security Features

* **Binary Magic-Byte Inspection:** Verifies raw byte headers (`FF D8 FF` for JPEG, `89 50 4E 47` for PNG, `52 49 46 46...57 45 42 50` for WEBP) to block extension spoofing attacks.
* **Proxy-Aware Sliding Window Rate Limiting:** Enforces client IP limits through reverse proxy headers (`X-Forwarded-For`).
* **Strict HTTP Security Headers:** Appends `Strict-Transport-Security` (HSTS), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `X-XSS-Protection`.
* **Zero Persistence / Privacy by Design:** Uploaded images are preprocessed in-memory byte streams and never written to disk.
* **Non-Root Container Execution:** Docker container runs as unprivileged user `appuser` (UID 1001).

---

## Automated Testing

Run the automated test suite covering all endpoints, security verifications, rate limiting, and batch inference:

```bash
pytest backend/tests/ -v
```

All 22 tests pass:
```text
backend/tests/test_api.py::test_health_endpoint PASSED
backend/tests/test_api.py::test_predict_valid_jpeg PASSED
backend/tests/test_api.py::test_predict_valid_png PASSED
backend/tests/test_api.py::test_predict_rejects_non_image PASSED
backend/tests/test_api.py::test_predict_rejects_oversized_file PASSED
backend/tests/test_api.py::test_predict_rejects_corrupted_image PASSED
backend/tests/test_api.py::test_magic_bytes_validation PASSED
backend/tests/test_api.py::test_inference_service_output_shape PASSED
backend/tests/test_api.py::test_get_models_endpoint PASSED
backend/tests/test_api.py::test_predict_with_efficientnet_model PASSED
backend/tests/test_api.py::test_predict_with_forensicnet_model PASSED
backend/tests/test_api.py::test_predict_with_invalid_model PASSED
backend/tests/test_api.py::test_predict_batch_valid PASSED
backend/tests/test_api.py::test_predict_batch_with_forensicnet PASSED
backend/tests/test_api.py::test_predict_batch_exceeds_max PASSED
backend/tests/test_api.py::test_predict_batch_partial_success PASSED
backend/tests/test_api.py::test_unavailable_model_returns_503 PASSED
backend/tests/test_api.py::test_security_headers_include_hsts PASSED
backend/tests/test_api.py::test_rate_limiter_uses_forwarded_for PASSED
backend/tests/test_api.py::test_batched_tensor_forward_pass PASSED
backend/tests/test_api.py::test_find_model_weights_path_env_override PASSED
backend/tests/test_api.py::test_static_asset_cache_control_headers PASSED
======================== 22 passed in 2.39s ========================
```

---

## Project Structure

```text
ai-image-detector/
├── .github/
│   └── workflows/
│       └── ci.yml                 # GitHub Actions CI workflow
├── backend/
│   ├── app/
│   │   ├── routes/predict.py      # REST endpoints (single & batch inference)
│   │   ├── services/inference.py  # PyTorch dual-engine inference service
│   │   ├── utils/security.py      # Magic-byte validation & security helpers
│   │   └── main.py                # FastAPI app, security middleware & asset caching
│   ├── ml/
│   │   ├── model_weights/         # Pre-trained weights (EfficientNet & ForensicNet)
│   │   ├── custom_model.py        # Tri-stream ForensicNet architecture
│   │   ├── dataset.py             # PyTorch dataset & transforms
│   │   ├── train.py               # EfficientNet fine-tuning pipeline
│   │   ├── train_custom.py        # ForensicNet training pipeline
│   │   └── evaluate.py            # Model benchmarking & ROC generator
│   ├── tests/
│   │   ├── conftest.py            # Synthetic image test fixtures
│   │   └── test_api.py            # 22 automated unit/integration tests
│   ├── .env.example               # Backend environment template
│   └── requirements.txt           # Pinned Python dependencies
├── frontend/
│   ├── public/                    # Favicon, SVG icons, robots, sitemap
│   ├── src/
│   │   ├── components/            # Scanner, Results, ModelSelector, ErrorBoundary
│   │   ├── pages/                 # Home, Detector, HowItWorks, About, FAQ
│   │   ├── services/api.ts        # API client with decoupled URL precedence
│   │   ├── styles/theme.css       # Reconciled cyberforensic styling system
│   │   ├── App.tsx                # Client-side router & navigation
│   │   └── Background3D.tsx       # Dynamic Three.js particle canvas
│   ├── package.json
│   └── vite.config.ts
├── screenshots/                   # Application demonstration previews
├── Dockerfile                     # Multi-stage production container build
├── docker-compose.yml             # Container orchestration config
├── run.py                         # All-in-one local launcher
├── start.sh                       # Linux/macOS start script
├── start.bat                      # Windows start script
├── requirements.txt               # Root buildpack compatibility pointer
├── LICENSE                        # MIT License
└── README.md
```

---

## License

Distributed under the [MIT License](LICENSE).


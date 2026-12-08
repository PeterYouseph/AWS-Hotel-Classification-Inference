# 🏨 AWS Hotel Price-Tier Classification & Inference

[![CI](https://github.com/PeterYouseph/AWS-Hotel-Classification-Inference/actions/workflows/ci.yml/badge.svg)](https://github.com/PeterYouseph/AWS-Hotel-Classification-Inference/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-OpenAPI%203.1-009688?logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/ML-XGBoost%20%7C%20scikit--learn-189AB4)
![AWS](https://img.shields.io/badge/AWS-SageMaker%20%7C%20S3%20%7C%20DynamoDB-FF9900?logo=amazonwebservices&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

End-to-end **ML Engineering & MLOps** platform that classifies hotel reservations into **3 price tiers** (**Economy ≤ €85**, **Mid-Range €85–€115**, **Premium ≥ €115**), trained on the [Kaggle Hotel Reservations dataset](https://www.kaggle.com/datasets/ahsan81/hotel-reservations-classification-dataset) with **Amazon SageMaker** and served via a production **FastAPI + Docker / AWS Lambda** inference service.

Designed for **zero train-serve skew** and **zero-friction evaluation**:
- Unified `scikit-learn` `ColumnTransformer` + `Pipeline` guarantees identical feature engineering, scaling, and encoding across training and serving.
- Supports **3 pluggable serving backends** via `MODEL_SOURCE`:
  - `local` — cached local `model.joblib` (auto-bootstrapped or pre-baked in Docker, zero AWS credentials required)
  - `s3` — downloads and caches the versioned model artifact once from Amazon S3 at startup
  - `sagemaker` — invokes a live **Amazon SageMaker Runtime** XGBoost endpoint

---

## Architecture

```mermaid
flowchart LR
    subgraph Train["Training &amp; Evaluation (src/ml/train.py &amp; notebooks/)"]
        Data["Kaggle CSV or Calibrated<br/>Synthetic Generator"] --> Pipe["sklearn Pipeline<br/>(Features + Scaler + OHE)"]
        Pipe --> Models["Multi-Model Benchmark<br/>(XGBoost · RF · LogReg · Dummy)"]
        Models --> Artifact["artifacts/model.joblib<br/>+ metrics.json / S3"]
    end

    Client["Client / Swagger UI"] --> API["FastAPI (src/api/app.py)<br/>+ Mangum Lambda Adapter"]
    API --> Engine["InferenceService<br/>(Cached Multi-Backend)"]

    Engine --> Local["Local / S3 Artifact<br/>(joblib)"]
    Engine --> SM["Amazon SageMaker<br/>Runtime Endpoint"]
    API --> Audit["Structured JSON Logs<br/>+ Optional DynamoDB"]
```

---

## Model Benchmarks

### 1. Reproducible Multi-Model Benchmark (`python -m src.ml.train`, 6,000 rows, Stratified 80/20 Split)
| Model | Accuracy | Macro F1 | Weighted F1 | ROC-AUC (OvR) |
| :--- | ---: | ---: | ---: | ---: |
| **Logistic Regression** | **0.7758** | **0.7356** | **0.7754** | **0.9011** |
| XGBoost (`multi:softprob`) | 0.7558 | 0.7016 | 0.7539 | 0.8858 |
| Random Forest | 0.7400 | 0.6616 | 0.7323 | 0.8725 |
| Dummy (Stratified Baseline) | 0.4083 | 0.3304 | 0.4078 | 0.5019 |

### 2. Full Kaggle Dataset — Amazon SageMaker XGBoost (`notebooks/sagemaker_train_model.ipynb`)
On the full non-linear Kaggle Hotel Reservations dataset (36,275 records), **XGBoost** achieved the strongest performance and was deployed to SageMaker:
- **Accuracy:** `83.10%` · **Precision:** `83.13%` · **Recall:** `83.10%` · **Weighted F1:** `83.11%`

*(Pass `--data-path path/to/Hotel_Reservations.csv` to `python -m src.ml.train` to reproduce the full Kaggle benchmark locally with the exact same pipeline.)*

---

## API Endpoints

Interactive OpenAPI documentation is served at **`/docs`** (Swagger UI) and **`/redoc`**.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` · `/health` | Health check, active backend (`local`/`s3`/`sagemaker`), and loaded model name |
| `GET` | `/api/v1/model/info` | Active model metadata, price-tier definitions, confusion matrix, and benchmark table |
| `POST` | `/api/v1/predict` | Single-reservation classification with per-tier probabilities, confidence, and latency |
| `POST` | `/api/v1/predict/batch` | Vectorized batch inference for up to 200 reservations in one request |

### Example Request (`POST /api/v1/predict`)

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "no_of_adults": 2,
    "no_of_children": 1,
    "no_of_weekend_nights": 2,
    "no_of_week_nights": 3,
    "type_of_meal_plan": "Meal Plan 2",
    "required_car_parking_space": 1,
    "room_type_reserved": "Room_Type 6",
    "lead_time": 30,
    "arrival_year": 2025,
    "arrival_month": 7,
    "arrival_date": 18,
    "market_segment_type": "Online",
    "repeated_guest": 0,
    "no_of_previous_cancellations": 0,
    "no_of_previous_bookings_not_canceled": 0,
    "no_of_special_requests": 2,
    "booking_status": "Not_Canceled"
  }'
```

### Example Response (`200 OK`)

```json
{
  "price_tier": 3,
  "tier_label": "Premium",
  "price_range": ">= €115 / night",
  "confidence": 0.9981,
  "probabilities": { "1": 0.0, "2": 0.0019, "3": 0.9981 },
  "model_name": "Logistic Regression",
  "model_source": "local",
  "latency_ms": 4.2
}
```

---

## Engineering Highlights

- **Eliminated Train-Serve Skew:** Replaced ad-hoc single-row `StandardScaler().fit_transform()` inference preprocessing with a serialized scikit-learn `Pipeline` (`add_domain_features` → `ColumnTransformer` → classifier), backed by a dedicated regression unit test.
- **Cached Startup Loading:** Model artifacts are loaded once into memory (never re-downloaded or re-unpickled per request), with safe tar-archive extraction against path traversal.
- **Feature Engineering:** Computes `total_guests`, `total_nights`, `weekend_ratio`, and cyclical month features (`sin`/`cos`) identically during training and inference.
- **Production AWS & Container Hygiene:** Least-privilege IAM in `serverless.yml`, non-blocking optional DynamoDB audit logging, Pydantic v2 input validation, and health-checked Docker image.

---

## Project Structure

```text
AWS-Hotel-Classification-Inference/
├── handler.py                      # AWS Lambda ASGI entrypoint (Mangum)
├── serverless.yml                  # Serverless Framework v3 (Python 3.12, least-privilege IAM)
├── Dockerfile                      # Pre-trains & serves FastAPI with healthcheck
├── docker-compose.yml              # One-command containerized launch
├── render.yaml                     # One-click Render cloud deployment blueprint
├── src/
│   ├── config.py                   # Pydantic settings & price-tier mapping
│   ├── schemas.py                  # Request/response Pydantic v2 contracts
│   ├── ml/
│   │   ├── features.py             # Shared domain features & ColumnTransformer
│   │   ├── dataset.py              # Kaggle CSV loader & calibrated synthetic generator
│   │   └── train.py                # 4-model training, evaluation & artifact export CLI
│   ├── services/
│   │   ├── inference.py            # Cached multi-backend engine (local / S3 / SageMaker)
│   │   └── audit_log.py            # Structured JSON & optional DynamoDB audit logger
│   └── api/app.py                  # FastAPI routes & OpenAPI documentation
├── tests/                          # ML regression, mocked AWS, FastAPI & Lambda tests
├── notebooks/                      # Original EDA, DynamoDB, and SageMaker training notebooks
├── artifacts/metrics.json          # Latest benchmark metrics report
├── .github/workflows/ci.yml        # Automated Ruff lint + Pytest CI
├── pyproject.toml                  # Packaging, Ruff, and Pytest config
└── requirements.txt                # Runtime dependencies
```

---

## Quickstart & Deployment

### 1. Run Locally (Zero AWS Account Needed)
```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Train & benchmark all 4 models (or pass --data-path Hotel_Reservations.csv)
python -m src.ml.train

# Launch FastAPI server
uvicorn src.api.app:app --reload
# Open Swagger UI at http://localhost:8000/docs
```

### 2. Run with Docker
```bash
docker compose up --build
# Open http://localhost:8000/docs
```

### 3. Deploy to Render (1-Click Free Cloud API)
1. Connect **`PeterYouseph/AWS-Hotel-Classification-Inference`** in [Render Blueprints](https://dashboard.render.com/blueprints).
2. Render builds the `Dockerfile`, pre-trains the model during image build, and serves `/docs`, `/health`, `/api/v1/predict`, and `/api/v1/model/info`.

### 4. Deploy to AWS Lambda + SageMaker / S3
```bash
export MODEL_SOURCE=sagemaker
export SAGEMAKER_ENDPOINT_NAME=hotel-price-tier-xgboost
serverless deploy --stage prod --region us-east-1
```

### 5. Run Tests & Linter
```bash
pip install -e ".[dev]"
ruff check src tests handler.py
pytest
```

---

## Credits & License

Originally built as a collaborative AWS ML project with [Pedro Montenegro](https://github.com/Montenegro-dev), [Natália Siqueira Cardoso](https://github.com/NataliaC-nala), and [Renan Mazzilli Dias](https://github.com/renan-mazzilli), later re-architected into a modular MLOps training and multi-backend inference service.

Released under the [MIT License](LICENSE).

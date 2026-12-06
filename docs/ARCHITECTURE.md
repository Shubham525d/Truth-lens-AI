# TruthLens AI — Architecture & API Documentation

## System Overview

TruthLens AI is a research-grade synthetic media forensics platform
using a 6-model ensemble with calibrated uncertainty quantification,
forensic-grade XAI, and generator fingerprinting.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     CLIENT                              │
│  React/TypeScript Frontend  │  API Consumers            │
└──────────────┬──────────────┴──────────────────────────-┘
               │ HTTP + WebSocket
┌──────────────▼──────────────────────────────────────────┐
│              FastAPI API  (port 8000)                   │
│  /analyze  /results  /forensics  /reports  /ws          │
│  Rate limiting · JWT auth · Request logging             │
└──────────────┬──────────────────────────────────────────┘
               │ Celery task dispatch
┌──────────────▼──────────────────────────────────────────┐
│         Redis (broker + result cache)                   │
└──────────────┬──────────────────────────────────────────┘
               │
┌──────────────▼──────────────────────────────────────────┐
│         Celery Workers  (3 replicas)                    │
│  ┌──────────────────────────────────────────────────┐   │
│  │         Detection Pipeline                       │   │
│  │  Stage 1: Parallel CNN Ensemble                  │   │
│  │    EfficientNet-B7 · ViT-Large · Frequency-CNN   │   │
│  │    Autoencoder · ResNet-152 · CLIP               │   │
│  │                                                  │   │
│  │  Stage 2: Forensic Analysis                      │   │
│  │    ELA · PRNU · Metadata · Face Geometry         │   │
│  │    Blink Rate · Lighting Consistency             │   │
│  │                                                  │   │
│  │  Stage 3: Meta-Learner Fusion (MLP + MC-Dropout) │   │
│  │    → Calibrated verdict + uncertainty interval   │   │
│  └──────────────────────────────────────────────────┘   │
└──────────────┬──────────────────────────────────────────┘
               │
┌──────────────▼──────────────────────────────────────────┐
│         PostgreSQL  (job records, user data)            │
└─────────────────────────────────────────────────────────┘
```

---

## API Reference

### Authentication
All endpoints accept:
- `Authorization: Bearer <jwt_token>` — for registered users
- `X-API-Key: <api_key>` — for programmatic access
- Anonymous access permitted (lower rate limits)

---

### POST /api/v1/analyze

Submit media for deepfake analysis.

**Request:** `multipart/form-data`
```
file:         binary   Image/video file (max 500MB)
modalities:   JSON     ["visual","audio","cross_modal","provenance"]
xai_level:    string   "basic" | "full" | "forensic"
generator_id: bool     Run generator fingerprinting
```

**Response 202:**
```json
{
  "job_id": "uuid",
  "status": "queued",
  "estimated_time_seconds": 15,
  "websocket_url": "/api/v1/ws/{job_id}"
}
```

---

### GET /api/v1/results/{job_id}

Poll for detection results.

**Response 200:**
```json
{
  "job_id": "uuid",
  "status": "complete",
  "verdict": {
    "authenticity_score": 0.94,
    "confidence": 0.87,
    "confidence_interval": [0.81, 0.93],
    "classification": "manipulated",
    "manipulation_type": "face_swap",
    "generator_hypothesis": "faceswap_deepfakes",
    "generator_confidence": 0.73
  },
  "evidence": {
    "visual": {
      "efficientnet_score": 0.96,
      "frequency_score": 0.89
    },
    "forensic": {
      "ela_anomaly": 0.91,
      "metadata_trust": 0.15
    },
    "provenance": {
      "c2pa_present": false,
      "provenance_trust_score": 0.08
    }
  },
  "suspicious_regions": [
    {
      "region_id": 1,
      "bbox": [0.2, 0.1, 0.4, 0.5],
      "anomaly_type": "face_boundary",
      "confidence": 0.94,
      "description": "Unnatural boundary between face and background"
    }
  ],
  "heatmap_url": "/api/v1/forensics/{job_id}/heatmap",
  "report_url": "/api/v1/reports/{job_id}/pdf"
}
```

---

### WebSocket /api/v1/ws/{job_id}

Real-time progress events:
```json
{"stage": "preprocessing",    "progress": 10, "message": "Loading media..."}
{"stage": "visual_detection",  "progress": 35, "message": "Running ensemble..."}
{"stage": "forensic_analysis", "progress": 55, "message": "ELA + metadata..."}
{"stage": "xai",               "progress": 85, "message": "Generating heatmaps..."}
{"stage": "complete",          "progress": 100, "result": {...}}
```

---

### GET /api/v1/forensics/{job_id}/heatmap
Returns JPEG Grad-CAM++ overlay image.

### GET /api/v1/forensics/{job_id}/ela
Returns JPEG Error Level Analysis map.

### GET /api/v1/reports/{job_id}/pdf
Generates and returns a legal-grade forensic PDF report.

### POST /api/v1/batch/analyze
Submit up to 20 files for parallel analysis.

### GET /api/v1/health
System health + loaded model status.

---

## Getting Started

### 1. Clone and configure
```bash
git clone https://github.com/your-org/truthlens-ai
cd truthlens-ai
cp .env.example .env
# Edit .env with your database/redis credentials and secret key
```

### 2. Start with Docker Compose
```bash
make dev
# API: http://localhost:8000/api/v1/docs
# Grafana: http://localhost:3001
```

### 3. Run database migrations
```bash
make migrate
```

### 4. Train the models (requires dataset)
```bash
# Download FaceForensics++ first (requires agreement at their website)
make train
```

### 5. Run bias audit before deployment
```bash
make bias-audit
# Must PASS before any production deployment
```

### 6. Run tests
```bash
make test
make test-cov
```

---

## Model Performance Targets

| Model           | FF++ c23 AUC | FF++ c40 AUC | Cross-dataset AUC |
|-----------------|-------------|-------------|-------------------|
| EfficientNet-B7 | > 0.97      | > 0.88      | > 0.82            |
| Frequency-CNN   | > 0.95      | > 0.90      | > 0.85            |
| Ensemble        | > 0.98      | > 0.92      | > 0.87            |

---

## Fairness Requirements

All models MUST pass bias audit before deployment:
- Max 5% FPR disparity across Fitzpatrick skin tone strata
- Max 5% FNR disparity across gender strata
- Evaluated on demographically balanced test set

---

## Legal & Ethical Use

TruthLens AI is designed for:
- Journalism and fact-checking organisations
- Law enforcement digital forensics
- Academic deepfake detection research
- Platform integrity and content moderation

**Not intended for:** surveillance, profiling, or identification of individuals
without consent. All analysis is on media content, not biometric identification.

Reports include mandatory limitations disclosures and must not be used as
standalone evidence in legal proceedings without expert forensic review.

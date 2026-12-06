# TruthLens AI 🔍

**Research-grade synthetic media forensics platform.**

TruthLens AI is an open-source deepfake and AI-generated media classification platform. It leverages ensemble PyTorch models (EfficientNet-B7 and Frequency CNN) to perform neural classification, frequency-domain forensic checking, and activation mapping.

---

## 🛠️ Key Features
*   **Ensemble Classification**: Combines visual feature CNNs (EfficientNet) and Discrete Cosine Transform (DCT) frequency analysis to inspect media authenticity.
*   **Unified Dashboard**: An elegant, dark-themed Single Page Application (SPA) dashboard containing Home, Image Detection, Video Temporal Detection, Batch Queue Processing, Reports Analytics, and Methodology pages.
*   **Grad-CAM Heatmaps**: Visually highlights anomalous GAN/diffusion manipulation regions.
*   **Interactive Simulation Mode**: Integrated live-demo mock features and history logger for testing client layouts directly.

---

## 📂 Project Structure
```text
truthlens-ai/
├── backend/
│   ├── api/                   # FastAPI routes, health endpoints, schemas, dependencies
│   ├── config/                # App configuration, logging, settings
│   ├── core/                  # Forensic analysis pipeline and PDF ReportEngine
│   ├── database/              # SQLite ORM models, migrations, and CRUD operations
│   ├── utils/                 # File helpers and PDF generators
│   ├── workers/               # Background task scheduler (Celery integration)
│   └── requirements.txt       # Python backend dependencies
├── frontend/
│   ├── index.html             # Main dashboard UI structure
│   ├── style.css              # Custom Vanilla CSS design system
│   └── app.js                 # Vanilla JS routers, particle backgrounds, and API fetch logic
├── ml/
│   ├── evaluation/            # PyTorch models inference and score calculation
│   └── models/                # CNN architecture backbones
├── saved_models/              # Model checkpoints directory (EfficientNet, Frequency CNN)
├── temp/                      # Directory for temporary file operations
├── uploads/                   # Upload directory for analyzing media
├── truthlens.db               # SQLite local database
└── .env                       # Environment variables config
```

---

## 🚀 Setup & Execution

The easiest way to run the entire TruthLens AI stack is using Docker Compose. This sets up the FastAPI backend, Celery worker, Redis cache, and Vite frontend automatically.

Make sure you have **Docker** and **Docker Compose** installed.

### Run with Docker Compose

```bash
# Start all services in the background
docker compose up -d --build
```

- **Frontend App**: `http://localhost:3000`
- **Backend API**: `http://localhost:8000/docs`

*To stop the services, run `docker compose down`.*

---

## 🔬 Tech Stack
*   **Backend**: Python, FastAPI, SQLAlchemy, Uvicorn, Celery, Redis, SQLite.
*   **Machine Learning**: PyTorch, torchvision, timm, OpenCV, NumPy, librosa.
*   **Frontend**: React, Vite, Framer Motion, TailwindCSS (Vanilla UI styles).
*   **Infrastructure**: Docker & Docker Compose.

---

## 📄 License
This project is licensed under the MIT License. Model weight checkpoints are subject to their respective training dataset licenses.

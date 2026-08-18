<div align="center">

# ✋ SignBridge AI

### Real-time Indian Sign Language (ISL) Recognition System

[![MIT License](https://img.shields.io/badge/License-MIT-cyan.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![React](https://img.shields.io/badge/React-19+-61DAFB.svg)](https://react.dev)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-FF6F00.svg)](https://tensorflow.org)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-00C7B7.svg)](https://mediapipe.dev)

**Camera → MediaPipe Landmark Extraction → WebSocket Stream → BiLSTM Model → Text → Speech**

🔒 Privacy-First · 🌐 Open-Source · ♿ Accessible · 🏠 Runs Locally

</div>

---

## 📖 Table of Contents

- [Overview](#-overview)
- [✨ Key Features](#-key-features)
- [🏗️ System Architecture](#️-system-architecture)
- [📁 Project Structure](#-project-structure)
- [💻 Prerequisites](#-prerequisites)
- [🚀 Quick Start Guide](#-quick-start-guide)
  - [Step 1: Clone Repository](#step-1-clone-repository)
  - [Step 2: Backend Setup (FastAPI)](#step-2-backend-setup-fastapi)
  - [Step 3: Frontend Setup (React + Vite)](#step-3-frontend-setup-react--vite)
  - [Step 4: Accessing the Application](#step-4-accessing-the-application)
- [🐳 Running with Docker](#-running-with-docker)
- [🧠 Model Training & Data Pipeline](#-model-training--data-pipeline)
  - [Automated Master Pipeline](#automated-master-pipeline)
  - [Manual Pipeline Steps](#manual-pipeline-steps)
- [🔌 API Endpoints](#-api-endpoints)
- [🧪 Running Tests](#-running-tests)
- [❓ Troubleshooting](#-troubleshooting)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)

---

## 🤖 Overview

**SignBridge AI** is an end-to-end, privacy-respecting assistive technology application designed for real-time Indian Sign Language (ISL) recognition. By extracting hand and pose keypoints directly in the browser via **MediaPipe** and sending low-latency landmark vectors over **WebSockets** to a **FastAPI + BiLSTM** backend, SignBridge AI converts sign gestures into text and spoken audio without streaming raw camera footage over any network.

---

## ✨ Key Features

- ⚡ **Real-time Gesture Recognition** — Ultra-low latency webcam sign detection at 20+ FPS.
- 🧠 **BiLSTM Deep Learning Model** — Bidirectional LSTM architecture tailored for temporal gesture sequence processing.
- ✋ **Multi-Hand & Pose Detection** — Simultaneous extraction of left hand, right hand, and upper-body pose landmarks.
- 🎯 **Smart Prediction Smoothing** — Confidence thresholding, majority voting windows, and cooldown mechanisms to reduce false positives.
- 📝 **Interactive Sentence Builder** — Automatically constructs, edits, and manages sentences from predicted sign streams.
- 🔊 **Text-to-Speech (TTS)** — Read translated sentences aloud using web browser speech synthesis.
- 🎮 **Interactive Practice & Learn Mode** — Practice ISL signs with interactive visual target indicators and real-time AI feedback.
- 🔒 **Privacy-First Architecture** — Video processing occurs locally in client browser memory; no raw video leaves your device.
- 🧪 **Demo Mode Support** — Full UI functionality and simulation mode available even without a pre-trained `.keras` model file.

---

## 🏗️ System Architecture

```
+-------------------------------------------------------------------------+
|                              CLIENT (Browser)                           |
|  +------------------+     +-------------------+     +----------------+  |
|  | Webcam Feed      | --> | MediaPipe Vision  | --> | 126 Hand +     |  |
|  | (Local Video)    |     | (Hands + Pose)    |     | 99 Pose Vector |  |
|  +------------------+     +-------------------+     +-------+--------+  |
+-------------------------------------------------------------|-----------+
                                                              | WebSocket (ws://localhost:8000/ws/predict)
                                                              v
+-------------------------------------------------------------------------+
|                              BACKEND (Python / FastAPI)                 |
|  +------------------+     +-------------------+     +----------------+  |
|  | Sequence Buffer  | --> | BiLSTM Inference  | --> | Prediction &   |  |
|  | (30 Frames)      |     | Engine (Keras)    |     | Confidence     |  |
|  +------------------+     +-------------------+     +-------+--------+  |
+-------------------------------------------------------------|-----------+
                                                              | JSON Response Stream
                                                              v
+-------------------------------------------------------------------------+
|                              CLIENT UI (React)                          |
|  +-------------------------------------------------------------------+  |
|  | Real-Time Subtitles -> Sentence Builder -> Text-To-Speech Output    |  |
|  +-------------------------------------------------------------------+  |
+-------------------------------------------------------------------------+
```

---

## 📁 Project Structure

```
SIGNBRIDGE/
├── backend/                  # FastAPI Backend Service
│   ├── app/
│   │   ├── api/              # API endpoints & WebSocket routing
│   │   ├── core/             # Application config and logger
│   │   ├── inference/        # BiLSTM inference engine & sequence buffer
│   │   ├── schemas/          # Pydantic data schemas
│   │   └── services/         # Landmark preprocessing & prediction smoother
│   ├── tests/                # Backend unit and integration tests
│   ├── Dockerfile            # Container definition for backend
│   └── requirements.txt      # Python dependencies
├── frontend/                 # React 19 + TypeScript + Vite Frontend
│   ├── src/
│   │   ├── components/       # CameraView, SentenceBuilder, PredictionDisplay, etc.
│   │   ├── hooks/            # Custom React hooks (useCamera, useFPS, useHistory)
│   │   ├── pages/            # Home, Learn, History, Settings, About
│   │   ├── services/         # MediaPipe, WebSocket, Speech Synthesis (TTS)
│   │   └── utils/            # Landmark drawing & canvas overlay helpers
│   ├── package.json          # Node dependencies & scripts
│   └── vite.config.ts        # Vite build & proxy configuration
├── training/                 # ML Pipeline & Model Training Framework
│   ├── models/               # BiLSTM architecture definitions
│   ├── preprocessing/        # Landmark normalization & data augmentation
│   ├── dataset_scanner.py    # Raw video dataset scanner & validator
│   ├── landmark_extractor.py # Offline MediaPipe video feature extraction
│   └── train.py              # Training execution script
├── tools/                    # ML Helper Scripts
│   ├── collect_data.py       # Collect custom sign video samples via webcam
│   ├── generate_synthetic.py # Synthetic data generator for rapid pipeline testing
│   ├── preprocess.py         # Batch feature extraction script
│   └── evaluate.py           # Model evaluation and confusion matrix generator
├── models/                   # Pre-trained models, labels.json & metadata
├── configs/                  # Yaml configurations for training & inference
├── train_pipeline.py         # Master automated end-to-end training pipeline
├── docker-compose.yml        # Docker Multi-container compose definition
└── README.md                 # Project documentation
```

---

## 💻 Prerequisites

Ensure you have the following installed on your system:

- **Node.js**: `v18.0.0` or higher ([Download Node.js](https://nodejs.org/))
- **Python**: `v3.11` or higher ([Download Python](https://www.python.org/))
- **Git**: Installed and configured ([Download Git](https://git-scm.com/))
- **Webcam**: Standard USB or built-in laptop camera
- *(Optional)* **Docker & Docker Compose**: For containerized deployment

---

## 🚀 Quick Start Guide

Follow these step-by-step instructions to get SignBridge AI up and running locally.

### Step 1: Clone Repository

```bash
git clone https://github.com/dhairyakumar018/SIGNBRIDGE.git
cd SIGNBRIDGE
```

---

### Step 2: Backend Setup (FastAPI)

1. Navigate to the backend directory:
   ```bash
   cd backend
   ```

2. Create a virtual environment:
   - **Windows (PowerShell / Command Prompt)**:
     ```powershell
     python -m venv venv
     .\venv\Scripts\activate
     ```
   - **macOS / Linux**:
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. Upgrade `pip` and install backend dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Create local environment configuration:
   - **Windows**:
     ```powershell
     copy .env.example .env
     ```
   - **macOS / Linux**:
     ```bash
     cp .env.example .env
     ```

5. Start the FastAPI server:
   ```bash
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```
   > ℹ️ Backend will run at `http://localhost:8000`. API documentation is available at `http://localhost:8000/docs`.

---

### Step 3: Frontend Setup (React + Vite)

Open a **new terminal window** and run the following:

1. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```

2. Install Node dependencies:
   ```bash
   npm install
   ```

3. Start the Vite development server:
   ```bash
   npm run dev
   ```
   > ℹ️ Frontend will run at `http://localhost:5173`.

---

### Step 4: Accessing the Application

1. Open your web browser (Chrome, Edge, or Firefox recommended) and navigate to:
   ```
   http://localhost:5173
   ```
2. Click **Start Camera** on the Home dashboard and grant browser permission to access your webcam.
3. Perform sign language gestures in front of your camera.
4. Watch real-time predictions appear on screen and form sentences!

---

## 🐳 Running with Docker

Alternatively, run the backend using Docker:

```bash
# Build and start container
docker compose up --build

# Run in background mode
docker compose up -d
```

To stop Docker containers:
```bash
docker compose down
```

---

## 🧠 Model Training & Data Pipeline

SignBridge AI comes with a complete automated ML pipeline for training custom Indian Sign Language (ISL) models.

### Automated Master Pipeline

Run the entire dataset scanning, landmark extraction, sequence building, training, evaluation, and model export in a single command:

```bash
python train_pipeline.py --dataset data/raw --epochs 100 --batch-size 32
```

### Manual Pipeline Steps

1. **Generate Synthetic Data (For Testing Pipeline)**:
   ```bash
   python tools/generate_synthetic_data.py
   ```

2. **Collect Data via Webcam**:
   ```bash
   python tools/collect_data.py
   ```

3. **Preprocess & Extract Landmarks**:
   ```bash
   python tools/preprocess.py
   ```

4. **Train BiLSTM Model**:
   ```bash
   python training/train.py --config configs/training.yaml
   ```

5. **Evaluate Model Performance**:
   ```bash
   python tools/evaluate.py --model models/best_model.keras
   ```

---

## 🔌 API Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `GET /` | GET | API Status & Welcome message |
| `GET /health` | GET | Health check status & loaded model info |
| `GET /model/info` | GET | Model metadata, labels, and input parameters |
| `POST /predict` | POST | Single sequence inference endpoint |
| `WS /ws/predict` | WebSocket | Real-time low-latency landmark vector stream |

---

## 🧪 Running Tests

### Backend Tests
Ensure your backend virtual environment is active:
```bash
cd backend
pytest
```

### Frontend Type Check & Linting
```bash
cd frontend
npm run lint
npm run build
```

---

## ❓ Troubleshooting

| Issue | Cause | Solution |
| :--- | :--- | :--- |
| **Webcam not starting** | Browser permission denied | Check browser URL bar icon and grant camera access permissions. |
| **WebSocket Connection Failed** | Backend server not running | Ensure FastAPI server is running on `http://localhost:8000`. |
| **Demo Mode Active** | Model `.keras` file missing | Demo mode allows full testing without model files. To train your model, run `python train_pipeline.py`. |
| **ModuleNotFoundError in Python** | Virtual environment not activated | Activate virtual environment (`venv\Scripts\activate` or `source venv/bin/activate`). |

---

## 🤝 Contributing

Contributions are warmly welcomed! Please read our [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) before submitting Pull Requests.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

<div align="center">

**SignBridge AI** — Empowering accessible communication through AI technology.

</div>

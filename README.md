# Train Scheduling

A train-delay prediction project with a React dashboard and a FastAPI backend. It uses trained machine-learning models and historical train data to estimate arrival and departure delays, including predictions propagated along a train's route.

## Features

- Browse supported trains and their route statistics.
- Predict arrival and departure delays at a station.
- Generate predictions for a train's full route, optionally starting from an initial delay.
- View model evaluation metrics.
- Train and evaluate random-forest delay models using a chronological date split.

## Requirements

- Python 3.10 or later
- Node.js and npm
- Git LFS to download the trained model files when cloning the repository

## Getting started

### 1. Clone the repository

```powershell
git clone https://github.com/chinmay22032004/train-scheduling.git
cd train-scheduling
git lfs pull
```

### 2. Start the backend

From the repository root, create and activate a virtual environment, then install the backend dependencies:

```powershell
python -m venv backend\venv
.\backend\venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
```

Start the API:

```powershell
python -m uvicorn main:app --app-dir backend --reload
```

The API is available at <http://127.0.0.1:8000>. Interactive API documentation is available at <http://127.0.0.1:8000/docs>.

### 3. Start the frontend

In a second terminal, install dependencies and start the Vite development server:

```powershell
cd frontend
npm ci
npm run dev
```

Open the local URL printed by Vite (by default, <http://localhost:5173>). The frontend uses `http://127.0.0.1:8000` as its default API URL. To use a different backend, set `VITE_API_URL` before starting the frontend, for example:

```powershell
$env:VITE_API_URL = "http://127.0.0.1:8000"
npm run dev
```

The backend allows the default Vite development origins. To allow different origins, set `ALLOWED_ORIGINS` to a comma-separated list of origins before starting the API.

## API endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | API health and model-loading status |
| `GET` | `/trains` | List trains and route endpoints |
| `GET` | `/stats` | Historical statistics for all trains |
| `GET` | `/stats/{train_name}` | Historical station statistics for one train |
| `GET` | `/metrics` | Model evaluation metrics |
| `POST` | `/predict` | Predict delay at a station |
| `POST` | `/route-predict` | Predict delays along a train's route |

Use the interactive documentation at `/docs` to inspect request schemas and try the endpoints.

## Tests and frontend checks

Run the backend API tests from the repository root:

```powershell
python -m pytest backend\tests
```

Run the frontend lint and production build from `frontend`:

```powershell
npm run lint
npm run build
```

## Data and model files

- `backend/train_data.csv` contains the training data.
- `backend/stats_baseline.json` and `backend/station_metadata.json` provide route and station statistics.
- `backend/ml_engine/` contains the trained models, label encoders, model metrics, and training script.
- `backend/data_pipeline/` contains scripts and raw data used by the data pipeline.

The `.joblib` model artifacts are stored with Git LFS. To retrain the models using the existing training dataset, run this from the repository root with the backend dependencies installed:

```powershell
python backend\ml_engine\train_model.py
```

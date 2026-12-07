# Traffic prediction ML pipeline

Inspection, preprocessing, **full LSTM**, **full GRU**, **full CNN-LSTM**, Spatial GRU training, and model comparison are implemented. The Flask API in `backend/` serves Spatial GRU inference to the React app. ARIMA is not trained.

## Dataset

Place the Kaggle file at:

`data/raw/traffic.csv`

Source: [fedesoriano/traffic-prediction-dataset](https://www.kaggle.com/datasets/fedesoriano/traffic-prediction-dataset)

Do not rename columns. Do not overwrite `data/raw/`.

## Setup

From the repository root. The commands below install dependencies and start the API. They do not train a model.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r ml/requirements.txt
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
$env:KERAS_BACKEND="torch"
.\.venv\Scripts\python.exe -m flask --app backend.app run --host 127.0.0.1 --port 5000
```

Inspection, preprocessing, `train_lstm`, `train_gru`, `train_cnn_lstm`, `train_spatial_gru`, and the scripts in `ml/evaluation/` already produced the files under `results/` and `models/`. Running them again rewrites those files. Do not run them when checking the submission.

If `data/raw/traffic.csv` is missing, data loading and simulation exit with download instructions from `ml/data/load_data.py`.

## Historical simulation

The CLI calls the existing `run_simulation()` function. It does not retrain a model. Details are in [SIMULATION_WORKFLOW.md](SIMULATION_WORKFLOW.md).

```powershell
$env:KERAS_BACKEND="torch"
.\.venv\Scripts\python.exe -m ml.simulation.cli simulate --datetime "2017-06-15T10:00"
```

That print-only command does not write a folder. `--output-dir` replaces files inside the directory you name. `results/simulation_runs/2017-06-15_10-00/` already exists, so do not pass that path again. A batch creates a new `results/simulation_experiments/batch_YYYYMMDD_HHMMSS/` directory and refuses an existing one. The stored three-hour batch is `results/simulation_experiments/batch_20261207_211941/`.

## Layout

| Path | Status |
| --- | --- |
| `ml/data/load_data.py` | implemented |
| `ml/data/inspect_data.py` | implemented |
| `ml/notebooks/01_dataset_inspection.ipynb` | implemented |
| `ml/data/preprocess.py` | implemented |
| `ml/data/clean_data.py` | implemented |
| `ml/features/` | implemented |
| `ml/training/sequence_generator.py` | implemented |
| `ml/models/lstm.py` | implemented |
| `ml/training/train_lstm.py` | full training + `--smoke` |
| `ml/models/gru.py` | implemented |
| `ml/training/train_gru.py` | full training |
| `ml/models/cnn_lstm.py` | implemented |
| `ml/training/train_cnn_lstm.py` | full training |
| `ml/evaluation/metrics.py` | implemented |
| `ml/evaluation/compare_models.py` | LSTM / GRU / CNN-LSTM comparison from saved metrics; rewrites `results/model_comparison.*` if run again |
| `ml/evaluation/compare_spatial_vs_baseline_gru.py` | same-period comparison; rewrites its report if run again |
| `ml/evaluation/ablation_spatial_features.py` | 13 / 23 / 43 / 53 feature ablation; rewrites `results/ablation/` if run again |
| `ml/training/train_spatial_gru.py` | Spatial GRU training; do not re-run for submission |
| `ml/inference/predictor.py` | implemented |
| `ml/simulation/cli.py` | historical simulation CLI; see `ml/SIMULATION_WORKFLOW.md` |
| `ml/simulation/batch.py` | one `run_simulation()` call per timestamp |
| `ml/simulation/experiment_statistics.py` | descriptive MAE, RMSE, and relationship summaries for one batch |
| `backend/` | Flask API; `POST /api/predict` and `POST /api/simulation` |
| ARIMA | not trained |

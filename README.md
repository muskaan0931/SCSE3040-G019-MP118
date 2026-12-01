# SCSE3040 MLOps Mini Project — Group G019 | MP118

**Problem:** MP118 — Fishing Boat Catch Prediction (Bhopal Fisherfolk Cooperative)  
**Target:** `catch_kg` (Regression, evaluated by MAE)

## Group Members (G019)

| Enrolment No. | Name | Primary Responsibility |
|---|---|---|
| S24CSEU2175 | Kommalapati Venkata Sai Gowtham | Data engineering, DVC, 7 data-quality investigations & cleaning |
| S24CSEU2095 | Muskan Singh | Model development (v1/v2), MLflow tracking & registry (`@champion`), retraining, validation, deployment integration, holdout predictions |
| S24CSEU0118 | Megha Sharma | PSI drift monitoring (6 numeric features), harbour-wise MAE analysis, monitoring findings |
| S24CSEU2060 | Arisha Ali | FastAPI service (`/predict`, `/health`), Pydantic validation rules, JSON logging |
| S24CSEU2067 | Abhishek Kalra | Docker (`mp118-api:1.0`), GitHub Actions CI, dependency consolidation, Kubernetes |

## Model Pipeline Quickstart (Muskan Singh)

1. **Install dependencies:**
   ```bash
   python3 -m pip install -r requirements.txt
   ```
2. **Run automated tests (uses synthetic fixtures & temp MLflow DB, no local CSVs required):**
   ```bash
   python3 -m pytest -q
   ```
3. **Train v1 models + register v1 & set `@champion` in MLflow (requires Gowtham's `data/processed/train_cleaned.csv`):**
   ```bash
   PYTHONPATH=src python3 -m mp118.train --params params.yaml
   ```
4. **Run chronological v2 retraining, 15% promotion check, & update `@champion`:**
   ```bash
   PYTHONPATH=src python3 -m mp118.retraining --params params.yaml
   ```
5. **Inspect MLflow UI:**
   ```bash
   mlflow ui --backend-store-uri sqlite:///mlflow.db
   ```
6. **Validate the champion model (`models/model.joblib`):**
   ```bash
   PYTHONPATH=src python3 -m mp118.model_validation --model-path models/model.joblib
   ```
7. **Generate final holdout predictions (`predictions/holdout_predictions.csv`):**
   ```bash
   PYTHONPATH=src python3 -m mp118.predict --params params.yaml
   ```

## Drift Monitoring & Harbour-Wise MAE (Megha Sharma)

1. **Compute 10-bin PSI drift (cleaned `train.csv` vs `later.csv`) and `v1` MAE per `harbour`:**
   ```bash
   PYTHONPATH=src python3 -m mp118.monitoring --params params.yaml --update-findings
   ```
   - Outputs `reports/monitoring_report.json` (most drifted feature, PSI per numeric column, `mae_by_group`, `worst_served_group`, and retraining trigger status) and updates `findings.yaml` / `reports/findings.yaml`.
2. **Run monitoring unit tests (synthetic fixtures, no local CSVs required):**
   ```bash
   PYTHONPATH=src python3 -m pytest tests/test_monitoring.py -v
   ```

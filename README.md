# SCSE3040 MLOps Mini Project — Group G019 | MP118

**Problem:** MP118 — Fishing Boat Catch Prediction (Bhopal Fisherfolk Cooperative)  
**Target:** `catch_kg` (Regression, evaluated by MAE)

## Group Members (G019)

| Enrolment No. | Name | Primary Responsibility |
|---|---|---|
| S24CSEU2175 | Kommalapati Venkata Sai Gowtham | Data engineering, DVC, 7 data-quality investigations & cleaning |
| S24CSEU2095 | Muskan Singh | Model development (v1), chronological retraining (v2), validation, deployment integration, holdout predictions |
| S24CSEU0118 | Megha Sharma | MLflow tracking/registry, `@champion` alias management, drift monitoring |
| S24CSEU2060 | Arisha Ali | FastAPI service, Pydantic schemas, JSON logging |
| S24CSEU2067 | Abhishek Kalra | Docker, GitHub Actions CI, dependency consolidation, Kubernetes |

## Model Pipeline Quickstart (Muskan Singh)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run automated tests (uses synthetic fixtures, no local CSVs required):**
   ```bash
   pytest -q
   ```
3. **Train v1 models (requires Gowtham's cleaned dataset at `data/processed/train_cleaned.csv`):**
   ```bash
   PYTHONPATH=src python3 -m mp118.train --params params.yaml
   ```
4. **Run chronological v2 retraining & 15% promotion check:**
   ```bash
   PYTHONPATH=src python3 -m mp118.retraining --params params.yaml
   ```
5. **Validate the champion model (`models/model.joblib`):**
   ```bash
   PYTHONPATH=src python3 -m mp118.model_validation --model-path models/model.joblib
   ```
6. **Generate final holdout predictions (`predictions/holdout_predictions.csv`):**
   ```bash
   PYTHONPATH=src python3 -m mp118.predict --params params.yaml
   ```

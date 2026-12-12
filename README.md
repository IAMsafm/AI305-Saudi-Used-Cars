# AI305 | Saudi Arabia Used Cars
Fall 2026 course project — data exploration, regression, classification and model deployment.

## Contents
- `Task1_DEA.py`, `Task2_Regression.py`, `Task3_Classification.py`: analysis and training source code.
- `UsedCarsSA_Unclean_EN.csv`: instructor-provided dataset (8,248 listings).
- `task1_outputs/`, `task2_outputs/`, `task3_outputs/`: original experimental outputs, including train/test splits, charts, CSV evaluation tables, prediction errors and final fitted model pipelines.
- `Task4_Deployment/`: tested Flask app, Dockerfile, requirements, PowerShell endpoint test and model files.
- `docs/`: report (10 pages; PDF and editable Word) and presentation (15 slides; PowerPoint with speaking notes and PDF).
- `evidence/`: original runtime screenshots and supplied build terminal excerpt.

## Results
| Task | Selected model | Held-out performance |
|---|---|---|
| Price regression | MLP | R² 0.8522, RMSE 31,071 SAR |
| Gear type | SVM | Accuracy 0.9354, macro F1 0.8689 |
| Fuel type | Decision tree | Accuracy 0.9745, macro F1 0.6207 |

## Reproduce the analysis (optional; original outputs already included)
Run from the project root, preferably in the original Python 3.13 environment. The original saved models were produced using scikit-learn 1.9.1. Exact results may vary with package versions; keep the original outputs for the report.
```powershell
python -m pip install -r requirements-training.txt
python Task1_DEA.py
python Task2_Regression.py
python Task3_Classification.py
```
For Task 4, the original models are already copied into `Task4_Deployment/models/`. No training is necessary.
```powershell
cd Task4_Deployment
docker build -t ai305-cars .
docker run -d --name ai305-cars-api -p 5000:5000 ai305-cars
docker ps
powershell -ExecutionPolicy Bypass -File .\test_api.ps1
docker logs ai305-cars-api
```
If the named container already exists, use `docker start ai305-cars-api` instead of creating it again. Stop it using `docker stop ai305-cars-api`.

## Team and submission
Lab section: L01. See `TEAM_CONTRIBUTIONS.md` for the assigned responsibilities and presentation allocation (7 + 7 + 6 minutes). The report and slides include the supplied team details. Sign the pledge and complete the references and AI-assistance disclosure in the editable report before exporting the final signed PDF. The repository should be private and the instructor should be granted access.

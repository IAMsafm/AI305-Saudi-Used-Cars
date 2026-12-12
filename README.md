# Saudi Arabia Used Cars — Machine Learning

AI305 | Introduction to Machine Learning | Fall 2026 | Lab L01

A machine learning project that explores the Saudi used-car market, predicts vehicle listing prices, and classifies vehicle attributes. The final regression and classification models are served through a Dockerized Flask API.

## Dataset

The dataset contains 8,248 used-car listings and 15 attributes, including manufacturer, model, manufacturing year, mileage, engine size, fuel type, transmission, region and price.

## Methodology

- **Exploratory data analysis:** Descriptive statistics, missing values, duplicate records, class distributions, price correlations and categorical feature associations.
- **Regression:** Linear Regression, Decision Tree, Random Forest, SVR and MLP.
- **Classification:** Logistic Regression, Decision Tree, Random Forest, SVM and MLP for both transmission and fuel type.
- **Evaluation:** An 80/20 train/test split, preprocessing pipelines, GridSearchCV and cross-validation. Classification model selection uses macro F1 to account for class imbalance.
- **Deployment:** Flask REST API running inside a Docker container.

## Results

| Prediction task | Selected model | Held-out performance |
| --- | --- | --- |
| Price prediction | MLP | R²: 0.8522; RMSE: 31,071 SAR |
| Transmission type | SVM | Accuracy: 93.54%; macro F1: 0.8689 |
| Fuel type | Decision Tree | Accuracy: 97.45%; macro F1: 0.6207 |

Models were selected using cross-validation. The lower macro F1 for fuel type reflects the difficulty of identifying minority classes.

## Repository structure

```text
.
├── Task1_DEA.py
├── Task2_Regression.py
├── Task3_Classification.py
├── UsedCarsSA_Unclean_EN.csv
├── requirements-training.txt
├── task1_outputs/          # Exploratory analysis and data splits
├── task2_outputs/          # Regression evaluation and trained model
├── task3_outputs/          # Classification evaluation and trained models
├── Task4_Deployment/       # Flask API, Dockerfile and model pipelines
├── docs/                   # Project report and presentation
└── evidence/               # Docker and API test evidence
```

## Run the prediction API

Prerequisite: Docker.

From the repository root:

```bash
cd Task4_Deployment
docker build -t ai305-cars .
docker run -d --name ai305-cars-api -p 5000:5000 ai305-cars
```

| Method | Endpoint | Output |
| --- | --- | --- |
| POST | `/predict-price` | Estimated vehicle price in SAR |
| POST | `/classify` | Predicted transmission type |

Test both endpoints using PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\test_api.ps1
docker logs ai305-cars-api
```

Both endpoints returned HTTP 200 during deployment testing. The saved model pipelines are included, so retraining is not required to run the API.

## Reproduce the experiments

Use Python 3.13 and install the training dependencies from the repository root:

```bash
python -m pip install -r requirements-training.txt
python Task1_DEA.py
python Task2_Regression.py
python Task3_Classification.py
```

The original models were saved using scikit-learn 1.9.1. Results may vary with dependency versions.

## Documentation

- [Final report](docs/AI305_Final_Report.pdf)
- [Final presentation](docs/AI305_Final_Presentation.pdf)
- [Deployment instructions](Task4_Deployment/README.md)
- [Team contributions](TEAM_CONTRIBUTIONS.md)

## Contributors

| Name | Responsibility |
| --- | --- |
| Abdulmalek Annawom | Data exploration and regression |
| Abdulaziz Ateeq | Classification and analysis |
| Ahmed Bin Hafeez | API deployment and project integration |

# AI MLflow Docker Project

## Project Overview
This project demonstrates Iris flower classification using Machine Learning, MLflow, and Docker.

## Technologies Used
- Python 3.11
- Scikit-learn
- MLflow
- Docker
- NumPy
- Pandas

## Machine Learning Model
Logistic Regression is used to classify Iris flowers.

## Dataset
The Iris dataset is loaded from Scikit-learn.

## Model Performance
Accuracy: 96.67%

## How to Run

Build Docker image:

```bash
docker build -t iris-mlflow .
```

Run Docker container:

```bash
docker run --rm iris-mlflow
```

## MLflow
MLflow is used to track model parameters, accuracy metrics, and model artifacts.

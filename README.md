# Auto-ML-Pipeline
Automated end-to-end classification framework powered by scikit-learn. Features dynamic feature preprocessing, automated hyperparameter tuning across candidate models, standard MLOps logging, and instant model artifact serialization for fast deployment.


## Auto ML Pipeline

> An end-to-end **AutoML & MLOps pipeline** built with **scikit-learn** that automatically preprocesses data, trains and tunes multiple machine learning models, selects the best-performing model, saves deployment artifacts, and performs automated inference testing.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Active-success)

## Overview

This project demonstrates a production-style **AutoML workflow** for tabular classification problems using **scikit-learn**. The pipeline automatically:

- Detects numerical and categorical features
- Builds preprocessing pipelines dynamically
- Trains multiple machine learning models
- Performs automated hyperparameter optimization
- Compares model performance
- Selects the best model
- Saves the trained model artifact
- Runs inference using the saved model
- Logs the entire training process for reproducibility

The project is designed as a lightweight AutoML framework and serves as a strong foundation for production-ready MLOps systems.

## Features

- Automatic feature type detection
- Dynamic preprocessing pipeline
- Missing value handling
- Numerical feature scaling
- Categorical encoding
- Multiple candidate ML algorithms
- Hyperparameter tuning with `RandomizedSearchCV`
- Automatic best model selection
- Model artifact serialization using Joblib
- End-to-end inference testing
- Structured logging for experiment tracking
- Modular and extensible codebase

## Project Structure

```text
Auto-ML-Pipeline/
│
├── artifacts/
│   └── best_pipeline.joblib
│
├── main.py
├── requirements.txt
└── README.md
```

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Joblib

## Candidate Models

The pipeline automatically evaluates multiple classification algorithms.

| Model | Purpose |
|--------|----------|
| Random Forest | Ensemble tree-based classifier |
| Histogram Gradient Boosting | Fast gradient boosting algorithm |
| Logistic Regression | Linear baseline classifier |

Each model undergoes automated hyperparameter tuning before evaluation.

## Pipeline Workflow

```text
Synthetic Dataset
        │
        ▼
Feature Type Detection
        │
        ▼
Preprocessing
├── Missing Value Imputation
├── Standard Scaling
└── One-Hot Encoding
        │
        ▼
Model Training
        │
        ▼
Hyperparameter Search
(RandomizedSearchCV)
        │
        ▼
Performance Evaluation
        │
        ▼
Best Model Selection
        │
        ▼
Model Serialization
(Joblib)
        │
        ▼
Inference Test
```

## Evaluation Metrics

Each candidate model is evaluated using:

- Weighted F1 Score
- Accuracy
- Precision
- Recall
- ROC-AUC Score
- Training Time

The model with the highest **Weighted F1 Score** is selected as the final deployment model.

## Installation

Clone the repository:

```bash
git clone https://github.com/Abhinav-cloud482/Auto-ML-Pipeline.git
cd Auto-ML-Pipeline
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Execute:

```bash
python main.py
```

The script will automatically:

1. Generate a synthetic dataset
2. Detect feature types
3. Build preprocessing pipelines
4. Train multiple ML models
5. Tune hyperparameters
6. Compare model performance
7. Save the best model
8. Load the saved model
9. Perform inference on a sample input

## Output

After successful execution:

```text
artifacts/
└── best_pipeline.joblib
```

This artifact contains the complete preprocessing and trained model pipeline and can be directly loaded for deployment.

## Example Logs

```text
Generating synthetic dataset...

Detected 6 numeric features
Detected 1 categorical feature

Starting Model Exploration...

Model: RandomForest        | F1: 0.97 | Acc: 0.97 | AUC: 0.99
Model: GradientBoosting    | F1: 0.98 | Acc: 0.98 | AUC: 0.99
Model: LogisticRegression  | F1: 0.91 | Acc: 0.91 | AUC: 0.95

Training Complete

Selected Best Model:
GradientBoosting

Saved deployment model artifact:
artifacts/best_pipeline.joblib

Sample Prediction:
1

Class Probabilities:
[0.02 0.98]

MLOps Pipeline executed successfully!
```

## AutoML Components

### Data Processing

- Automatic numeric/categorical feature detection
- Missing value imputation
- Feature scaling
- One-hot encoding

### Model Search

- Multiple candidate models
- Randomized hyperparameter optimization
- Cross-validation

### Model Selection

- Performance comparison
- Best model tracking
- Automatic artifact generation

### Inference

- Reload saved pipeline
- Predict on unseen data
- Probability estimation

## Future Improvements

- MLflow experiment tracking
- XGBoost support
- LightGBM support
- CatBoost integration
- Optuna hyperparameter optimization
- SHAP explainability
- Feature importance visualization
- REST API with FastAPI
- Docker support
- CI/CD pipeline
- Kubernetes deployment
- Model versioning
- Automated retraining
- Dataset validation with Great Expectations
- Drift detection

## Learning Objectives

This project demonstrates several important machine learning engineering concepts:

- Automated preprocessing pipelines
- Feature engineering
- Hyperparameter tuning
- Cross-validation
- Model comparison
- Model serialization
- Reproducible ML workflows
- Basic MLOps practices
- End-to-end deployment pipeline

## Use Cases

- Binary classification problems
- Rapid ML experimentation
- AutoML demonstrations
- MLOps learning projects
- Portfolio projects
- Machine learning interviews
- Production pipeline templates

## Contributing

Contributions are welcome.

To contribute:

1. Fork the repository.
2. Create a feature branch.
3. Commit your changes.
4. Push to your fork.
5. Open a Pull Request.

## License

This project is licensed under the MIT License.

## Author

**Abhinav Dixit**

GitHub: [Abhinav Dixit](https://github.com/Abhinav-cloud482)

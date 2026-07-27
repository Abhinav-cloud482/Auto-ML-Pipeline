import os
import time
import logging
import joblib
import numpy as np
import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

# Models to evaluate
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

# Configure logging for MLOps tracking
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("AutoMLPipeline")


class AutoMLTrainer:
    """Automated Machine Learning pipeline for tabular classification tasks."""

    def __init__(self, target_column: str, artifact_dir: str = "artifacts"):
        self.target_column = target_column
        self.artifact_dir = artifact_dir
        self.best_model_info = None
        
        os.makedirs(self.artifact_dir, exist_ok=True)

    def _build_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        """Dynamically builds a ColumnTransformer based on feature data types."""
        numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
        categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

        logger.info(f"Detected {len(numeric_features)} numeric features and {len(categorical_features)} categorical features.")

        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric_features),
                ("cat", categorical_transformer, categorical_features)
            ]
        )
        return preprocessor

    def _get_candidate_models(self) -> dict:
        """Defines candidate models and hyperparameter search spaces."""
        return {
            "RandomForest": {
                "model": RandomForestClassifier(random_state=42),
                "params": {
                    "classifier__n_estimators": [50, 100, 200],
                    "classifier__max_depth": [None, 10, 20],
                    "classifier__min_samples_split": [2, 5]
                }
            },
            "GradientBoosting": {
                "model": HistGradientBoostingClassifier(random_state=42),
                "params": {
                    "classifier__learning_rate": [0.01, 0.1, 0.2],
                    "classifier__max_iter": [50, 100],
                    "classifier__max_leaf_nodes": [15, 31, 63]
                }
            },
            "LogisticRegression": {
                "model": LogisticRegression(random_state=42, max_iter=1000),
                "params": {
                    "classifier__C": [0.01, 0.1, 1.0, 10.0],
                    "classifier__penalty": ["l2"]
                }
            }
        }

    def fit(self, df: pd.DataFrame, n_iter_search: int = 5):
        """Executes full AutoML search across candidate models."""
        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        preprocessor = self._build_preprocessor(X)
        candidate_models = self._get_candidate_models()

        best_score = -1.0
        best_pipeline = None
        best_name = ""

        logger.info("--- Starting Model Exploration & Tuning ---")

        for name, config in candidate_models.items():
            start_time = time.time()
            
            full_pipeline = Pipeline(steps=[
                ("preprocessor", preprocessor),
                ("classifier", config["model"])
            ])

            search = RandomizedSearchCV(
                full_pipeline,
                param_distributions=config["params"],
                n_iter=n_iter_search,
                cv=3,
                scoring="f1_weighted",
                random_state=42,
                n_jobs=-1
            )

            search.fit(X_train, y_train)
            elapsed_time = round(time.time() - start_time, 2)

            y_pred = search.predict(X_test)
            y_proba = search.predict_proba(X_test)[:, 1] if hasattr(search, "predict_proba") else None

            acc = accuracy_score(y_test, y_pred)
            precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted")
            auc = roc_auc_score(y_test, y_proba) if y_proba is not None else 0.0

            logger.info(
                f"Model: {name:<18} | F1: {f1:.4f} | Acc: {acc:.4f} | "
                f"AUC: {auc:.4f} | Time: {elapsed_time}s"
            )

            if f1 > best_score:
                best_score = f1
                best_pipeline = search.best_estimator_
                best_name = name

        logger.info("--- Training Complete ---")
        logger.info(f"Selected Best Model: {best_name} with Weighted F1: {best_score:.4f}")

        # Save model artifact
        artifact_path = os.path.join(self.artifact_dir, "best_pipeline.joblib")
        joblib.dump(best_pipeline, artifact_path)
        logger.info(f"Saved deployment model artifact to: {artifact_path}")

        self.best_model_info = {
            "model_name": best_name,
            "f1_score": best_score,
            "artifact_path": artifact_path
        }


def generate_synthetic_data(n_samples: int = 1000) -> pd.DataFrame:
    """Generates synthetic dataset containing numerical and categorical features."""
    X_raw, y = make_classification(
        n_samples=n_samples,
        n_features=6,
        n_informative=4,
        n_redundant=2,
        random_state=42
    )
    df = pd.DataFrame(X_raw, columns=[f"num_feat_{i}" for i in range(6)])
    
    # Introduce categorical feature and missing values for reality check
    categories = np.random.choice(["low", "medium", "high"], size=n_samples)
    df["cat_feat_0"] = categories
    
    # Inject sparse null values
    df.loc[df.sample(frac=0.05, random_state=42).index, "num_feat_0"] = np.nan
    df["target"] = y
    
    return df


if __name__ == "__main__":
    logger.info("1. Generating synthetic tabular dataset...")
    data = generate_synthetic_data(n_samples=1500)

    logger.info("2. Initializing AutoML Trainer...")
    automl = AutoMLTrainer(target_column="target")

    logger.info("3. Running AutoML Pipeline Search...")
    automl.fit(data, n_iter_search=4)

    logger.info("4. Testing Inference Pipeline with Model Artifact...")
    saved_model = joblib.load(automl.best_model_info["artifact_path"])
    
    # Simulate fresh incoming record
    sample_payload = pd.DataFrame([{
        "num_feat_0": 0.5,
        "num_feat_1": -1.2,
        "num_feat_2": 0.88,
        "num_feat_3": 2.1,
        "num_feat_4": -0.4,
        "num_feat_5": 0.05,
        "cat_feat_0": "medium"
    }])

    prediction = saved_model.predict(sample_payload)[0]
    probabilities = saved_model.predict_proba(sample_payload)[0]

    logger.info(f"Sample Payload Prediction: {prediction}")
    logger.info(f"Class Probabilities: {probabilities}")
    logger.info("MLOps Pipeline executed successfully!")
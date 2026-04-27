"""
Classification models for vaccine hesitancy prediction.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Union, Dict, Any
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.preprocessing import LabelEncoder


class HesitancyClassifier:
    """
    Classification models for predicting vaccine sentiment/hesitancy.
    Supports XGBoost, Random Forest, SVM, Logistic Regression, and MLP.
    """

    MODELS = {
        "xgboost": {
            "class": "xgboost.XGBClassifier",
            "params": {
                "n_estimators": 100,
                "max_depth": 6,
                "learning_rate": 0.1,
                "random_state": 42
            }
        },
        "random_forest": {
            "class": "sklearn.ensemble.RandomForestClassifier",
            "params": {
                "n_estimators": 100,
                "max_depth": 10,
                "random_state": 42,
                "n_jobs": -1
            }
        },
        "svm": {
            "class": "sklearn.svm.SVC",
            "params": {
                "kernel": "rbf",
                "C": 1.0,
                "probability": True,
                "random_state": 42
            }
        },
        "logistic_regression": {
            "class": "sklearn.linear_model.LogisticRegression",
            "params": {
                "max_iter": 1000,
                "random_state": 42,
                "n_jobs": -1
            }
        },
        "mlp": {
            "class": "sklearn.neural_network.MLPClassifier",
            "params": {
                "hidden_layer_sizes": (128, 64),
                "activation": "relu",
                "solver": "adam",
                "max_iter": 500,
                "random_state": 42
            }
        },
        "gradient_boosting": {
            "class": "sklearn.ensemble.GradientBoostingClassifier",
            "params": {
                "n_estimators": 100,
                "max_depth": 5,
                "learning_rate": 0.1,
                "random_state": 42
            }
        }
    }

    PARAM_GRIDS = {
        "xgboost": {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5, 7, 10],
            "learning_rate": [0.01, 0.05, 0.1, 0.2]
        },
        "random_forest": {
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 10, 15, None],
            "min_samples_split": [2, 5, 10]
        },
        "svm": {
            "C": [0.1, 1, 10],
            "kernel": ["linear", "rbf"],
            "gamma": ["scale", "auto"]
        },
        "logistic_regression": {
            "C": [0.1, 1, 10],
            "solver": ["lbfgs", "saga"]
        },
        "mlp": {
            "hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
            "alpha": [0.0001, 0.001, 0.01]
        }
    }

    def __init__(self, model_name: str = "xgboost"):
        """
        Initialize the classifier.

        Args:
            model_name: Name of the model to use.
        """
        if model_name not in self.MODELS:
            raise ValueError(f"Unknown model: {model_name}. Choose from {list(self.MODELS.keys())}")

        self.model_name = model_name
        self.model = None
        self.label_encoder = LabelEncoder()
        self._init_model()

    def _init_model(self):
        """Initialize the model instance."""
        model_config = self.MODELS[self.model_name]
        class_path = model_config["class"]
        params = model_config["params"]

        # Import and instantiate the model
        if class_path.startswith("xgboost"):
            import xgboost as xgb
            self.model = xgb.XGBClassifier(**params)
        elif class_path.startswith("sklearn.ensemble.RandomForestClassifier"):
            from sklearn.ensemble import RandomForestClassifier
            self.model = RandomForestClassifier(**params)
        elif class_path.startswith("sklearn.ensemble.GradientBoostingClassifier"):
            from sklearn.ensemble import GradientBoostingClassifier
            self.model = GradientBoostingClassifier(**params)
        elif class_path.startswith("sklearn.svm"):
            from sklearn.svm import SVC
            self.model = SVC(**params)
        elif class_path.startswith("sklearn.linear_model"):
            from sklearn.linear_model import LogisticRegression
            self.model = LogisticRegression(**params)
        elif class_path.startswith("sklearn.neural_network"):
            from sklearn.neural_network import MLPClassifier
            self.model = MLPClassifier(**params)

    def train(
        self,
        X_train: Union[np.ndarray, "scipy.sparse.spmatrix"],
        y_train: np.ndarray
    ) -> "HesitancyClassifier":
        """
        Train the model.

        Args:
            X_train: Training features.
            y_train: Training labels.

        Returns:
            Self for chaining.
        """
        # Encode labels if they are strings
        if y_train.dtype == object:
            y_train = self.label_encoder.fit_transform(y_train)

        print(f"Training {self.model_name}...")
        self.model.fit(X_train, y_train)
        print("Training complete!")
        return self

    def predict(self, X: Union[np.ndarray, "scipy.sparse.spmatrix"]) -> np.ndarray:
        """
        Make predictions.

        Args:
            X: Features to predict.

        Returns:
            Predicted labels.
        """
        predictions = self.model.predict(X)

        # Decode labels if encoder was used
        if hasattr(self.label_encoder, "classes_") and len(self.label_encoder.classes_) > 0:
            predictions = self.label_encoder.inverse_transform(predictions)

        return predictions

    def predict_proba(self, X: Union[np.ndarray, "scipy.sparse.spmatrix"]) -> np.ndarray:
        """
        Get prediction probabilities.

        Args:
            X: Features to predict.

        Returns:
            Probability matrix.
        """
        return self.model.predict_proba(X)

    def tune_hyperparameters(
        self,
        X: Union[np.ndarray, "scipy.sparse.spmatrix"],
        y: np.ndarray,
        cv: int = 5,
        scoring: str = "f1_weighted",
        n_jobs: int = -1
    ) -> Dict[str, Any]:
        """
        Perform hyperparameter tuning with GridSearchCV.

        Args:
            X: Training features.
            y: Training labels.
            cv: Number of cross-validation folds.
            scoring: Scoring metric.
            n_jobs: Number of parallel jobs.

        Returns:
            Dictionary with best parameters and score.
        """
        # Encode labels
        if y.dtype == object:
            y = self.label_encoder.fit_transform(y)

        param_grid = self.PARAM_GRIDS.get(self.model_name, {})
        if not param_grid:
            print(f"No parameter grid defined for {self.model_name}")
            return {}

        print(f"Tuning hyperparameters for {self.model_name}...")
        cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

        grid_search = GridSearchCV(
            self.model,
            param_grid,
            cv=cv_strategy,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=1
        )

        grid_search.fit(X, y)

        self.model = grid_search.best_estimator_

        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best {scoring} score: {grid_search.best_score_:.4f}")

        return {
            "best_params": grid_search.best_params_,
            "best_score": grid_search.best_score_,
            "cv_results": grid_search.cv_results_
        }

    def save(self, filepath: Union[str, Path]):
        """
        Save the trained model.

        Args:
            filepath: Path to save the model.
        """
        data = {
            "model": self.model,
            "model_name": self.model_name,
            "label_encoder": self.label_encoder
        }
        joblib.dump(data, filepath)
        print(f"Model saved to {filepath}")

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "HesitancyClassifier":
        """
        Load a saved model.

        Args:
            filepath: Path to the saved model.

        Returns:
            HesitancyClassifier instance.
        """
        data = joblib.load(filepath)
        classifier = cls.__new__(cls)
        classifier.model = data["model"]
        classifier.model_name = data["model_name"]
        classifier.label_encoder = data["label_encoder"]
        return classifier


class ModelEvaluator:
    """
    Evaluate and compare classification models.
    """

    def __init__(self):
        """Initialize the evaluator."""
        self.results = {}

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        model_name: str = "model"
    ) -> Dict[str, Any]:
        """
        Evaluate model predictions.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            y_proba: Prediction probabilities.
            model_name: Name for the model.

        Returns:
            Dictionary with evaluation metrics.
        """
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
            "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
            "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "confusion_matrix": confusion_matrix(y_true, y_pred),
            "classification_report": classification_report(y_true, y_pred)
        }

        self.results[model_name] = metrics

        # Print summary
        print(f"\n{model_name} Evaluation Results:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision_weighted']:.4f}")
        print(f"  Recall:    {metrics['recall_weighted']:.4f}")
        print(f"  F1 Score:  {metrics['f1_weighted']:.4f}")

        return metrics

    def compare_models(self) -> pd.DataFrame:
        """
        Compare all evaluated models.

        Returns:
            DataFrame with model comparison.
        """
        comparison = []
        for model_name, metrics in self.results.items():
            comparison.append({
                "Model": model_name,
                "Accuracy": metrics["accuracy"],
                "Precision": metrics["precision_weighted"],
                "Recall": metrics["recall_weighted"],
                "F1": metrics["f1_weighted"]
            })

        df = pd.DataFrame(comparison)
        return df.sort_values("F1", ascending=False).reset_index(drop=True)


def train_and_evaluate_models(
    X_train: Union[np.ndarray, "scipy.sparse.spmatrix"],
    X_test: Union[np.ndarray, "scipy.sparse.spmatrix"],
    y_train: np.ndarray,
    y_test: np.ndarray,
    model_names: Optional[list] = None
) -> tuple:
    """
    Train and evaluate multiple models.

    Args:
        X_train: Training features.
        X_test: Test features.
        y_train: Training labels.
        y_test: Test labels.
        model_names: List of model names to train.

    Returns:
        Tuple of (best_classifier, evaluator, comparison_df).
    """
    if model_names is None:
        model_names = ["xgboost", "random_forest", "logistic_regression"]

    evaluator = ModelEvaluator()
    classifiers = {}

    for model_name in model_names:
        print(f"\n{'='*50}")
        classifier = HesitancyClassifier(model_name)
        classifier.train(X_train, y_train)

        y_pred = classifier.predict(X_test)
        y_proba = classifier.predict_proba(X_test) if hasattr(classifier.model, "predict_proba") else None

        evaluator.evaluate(y_test, y_pred, y_proba, model_name)
        classifiers[model_name] = classifier

    comparison = evaluator.compare_models()
    print(f"\n{'='*50}")
    print("\nModel Comparison:")
    print(comparison.to_string(index=False))

    best_model_name = comparison.iloc[0]["Model"]
    best_classifier = classifiers[best_model_name]
    print(f"\nBest model: {best_model_name}")

    return best_classifier, evaluator, comparison

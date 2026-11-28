"""MLflow integration: log model, metrics, artifacts, register to Unity Catalog."""

import os
import tempfile
import mlflow
from mlflow.models import infer_signature
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator


def log_model_to_mlflow(
    model: BaseEstimator,
    model_name: str,
    metrics: dict,
    X_train: pd.DataFrame,
    y_pred_proba: np.ndarray,
    shap_fig=None,
    calibration_fig=None,
    roc_fig=None,
    model_params: dict = None,
):
    """
    Log model, params, metrics, artifacts to MLflow.

    Args:
        model: trained sklearn or LightGBM model
        model_name: human-readable model name (e.g., "LightGBM v1")
        metrics: dict of metric name -> value
        X_train: training features (for signature)
        y_pred_proba: predictions on test set (for input example)
        shap_fig: matplotlib figure (SHAP plot)
        calibration_fig: matplotlib figure (calibration curve)
        roc_fig: matplotlib figure (ROC curve)
        model_params: dict of hyperparameters to log

    Returns:
        MLflow run ID
    """
    with mlflow.start_run(run_name=model_name) as run:
        # Log params
        if model_params:
            for key, value in model_params.items():
                mlflow.log_param(key, value)

        # Log metrics
        for metric_name, metric_value in metrics.items():
            if isinstance(metric_value, (int, float, np.number)):
                mlflow.log_metric(metric_name, float(metric_value))

        # Infer signature
        y_pred = (y_pred_proba >= 0.5).astype(int)
        signature = infer_signature(X_train, y_pred)

        # Log model (sklearn flavor)
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            signature=signature,
            input_example=X_train.iloc[:5],
        )

        # Log artifacts (plots)
        if shap_fig:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                shap_fig.savefig(tmp.name, dpi=100, bbox_inches="tight")
                mlflow.log_artifact(tmp.name, artifact_path="plots")
                os.unlink(tmp.name)

        if calibration_fig:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                calibration_fig.savefig(tmp.name, dpi=100, bbox_inches="tight")
                mlflow.log_artifact(tmp.name, artifact_path="plots")
                os.unlink(tmp.name)

        if roc_fig:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                roc_fig.savefig(tmp.name, dpi=100, bbox_inches="tight")
                mlflow.log_artifact(tmp.name, artifact_path="plots")
                os.unlink(tmp.name)

        # Log model card
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as tmp:
            with open("docs/MODEL_CARD.md") as f:
                tmp.write(f.read())
            tmp.flush()
            mlflow.log_artifact(tmp.name, artifact_path="docs")
            os.unlink(tmp.name)

        run_id = run.info.run_id
        print(f"✓ Logged to MLflow: run_id={run_id}")
        return run_id


def register_model_to_uc(
    run_id: str,
    model_uri: str,
    catalog: str,
    schema: str,
    model_name: str,
    alias: str = "challenger",
):
    """
    Register model to Unity Catalog with alias.

    Args:
        run_id: MLflow run ID
        model_uri: e.g., "runs:/abc123/model"
        catalog: UC catalog name
        schema: UC schema name
        model_name: UC model name (without catalog.schema prefix)
        alias: "champion" or "challenger"

    Returns:
        Registered model version
    """
    uc_model_name = f"{catalog}.{schema}.{model_name}"

    # Register
    model_version = mlflow.register_model(model_uri, uc_model_name)
    version_num = model_version.version

    # Set alias
    mlflow.set_registered_model_alias(uc_model_name, alias, version_num)

    print(f"✓ Registered to UC: {uc_model_name} v{version_num}, alias={alias}")
    return model_version


def get_champion_metrics(catalog: str, schema: str, model_name: str):
    """Fetch champion model metrics from MLflow."""
    uc_model_name = f"{catalog}.{schema}.{model_name}"
    client = mlflow.tracking.MlflowClient()

    try:
        champion_version = client.get_model_version_by_alias(uc_model_name, "champion")
        champion_run_id = champion_version.run_id

        champion_run = client.get_run(champion_run_id)
        return champion_run.data.metrics
    except Exception as e:
        print(f"No champion found: {e}")
        return None


def set_champion_alias(catalog: str, schema: str, model_name: str, version: int):
    """Promote challenger to champion."""
    uc_model_name = f"{catalog}.{schema}.{model_name}"
    mlflow.set_registered_model_alias(uc_model_name, "champion", version)
    print(f"✓ Promoted v{version} to champion: {uc_model_name}")

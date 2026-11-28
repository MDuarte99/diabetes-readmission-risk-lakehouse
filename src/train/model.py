"""Model training: LightGBM and logistic regression baselines."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

try:
    from src.train.metrics import compute_metrics
except ImportError:
    from .metrics import compute_metrics


def prepare_data_no_leakage(X, y, split_key, test_size=0.2, random_state=42):
    """
    Split by patient (split_key) to avoid leakage: same patient never in train and test.

    Args:
        X: features DataFrame
        y: target Series
        split_key: column name for stratification (e.g., 'patient_nbr')
        test_size: fraction for test set
        random_state: seed

    Returns:
        (X_train, X_test, y_train, y_test)
    """
    unique_keys = X[split_key].unique()
    np.random.seed(random_state)
    test_keys = np.random.choice(
        unique_keys, size=int(len(unique_keys) * test_size), replace=False
    )
    test_mask = X[split_key].isin(test_keys)
    train_mask = ~test_mask

    X_train = X[train_mask].drop(columns=[split_key])
    X_test = X[test_mask].drop(columns=[split_key])
    y_train = y[train_mask]
    y_test = y[test_mask]

    print(f"Train: {len(y_train)} rows, Test: {len(y_test)} rows")
    print(f"Train label dist: {y_train.value_counts().to_dict()}")
    print(f"Test label dist: {y_test.value_counts().to_dict()}")

    return X_train, X_test, y_train, y_test


def train_logistic_regression(X_train, y_train, X_test, y_test):
    """Train logistic regression baseline."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Class weight to handle imbalance
    class_weight = "balanced"
    model = LogisticRegression(class_weight=class_weight, max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    metrics = compute_metrics(y_test.values, y_pred_proba)

    print(f"Logistic Regression: PR-AUC={metrics['pr_auc']:.3f}, ROC-AUC={metrics['roc_auc']:.3f}")
    return model, metrics, y_pred_proba


def train_lightgbm(X_train, y_train, X_test, y_test, params: dict = None):
    """Train LightGBM with class weight for imbalance."""
    if params is None:
        params = {
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": 10,
            "min_child_samples": 20,
            "reg_lambda": 1.0,
            "is_unbalance": True,  # Handle class imbalance
        }

    train_data = lgb.Dataset(X_train, label=y_train)
    test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

    model = lgb.train(
        params,
        train_data,
        num_boost_round=300,
        valid_sets=[test_data],
        valid_names=["test"],
        callbacks=[
            lgb.early_stopping(50),
            lgb.log_evaluation(period=50),
        ],
    )

    y_pred_proba = model.predict(X_test)
    metrics = compute_metrics(y_test.values, y_pred_proba)

    print(f"LightGBM: PR-AUC={metrics['pr_auc']:.3f}, ROC-AUC={metrics['roc_auc']:.3f}")
    return model, metrics, y_pred_proba


def compare_models(X_train, y_train, X_test, y_test):
    """Train baselines and return results."""
    results = {}

    # Logistic regression
    lr_model, lr_metrics, lr_pred = train_logistic_regression(X_train, y_train, X_test, y_test)
    results["logistic_regression"] = {"model": lr_model, "metrics": lr_metrics, "pred": lr_pred}

    # LightGBM
    lgb_model, lgb_metrics, lgb_pred = train_lightgbm(X_train, y_train, X_test, y_test)
    results["lightgbm"] = {"model": lgb_model, "metrics": lgb_metrics, "pred": lgb_pred}

    return results

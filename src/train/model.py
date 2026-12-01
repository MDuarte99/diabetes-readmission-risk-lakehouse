"""Model training: LightGBM and logistic regression baselines."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

try:
    from src.train.metrics import compute_metrics
except ImportError:
    from .metrics import compute_metrics


def prepare_data_no_leakage(X, y, split_key, test_size=0.2, val_size=0.1, random_state=42):
    """
    Split by patient (split_key) into train/val/test to avoid leakage: a given
    patient's encounters never appear in more than one split.

    The validation split is carved out of the training patients (after the test
    patients are set aside) and exists ONLY to drive LightGBM early stopping.
    It must never be used to compute the metrics reported as final performance
    -- those come from the untouched test split, which the model never sees
    during training or model selection.

    Args:
        X: features DataFrame (must include the split_key column)
        y: target Series
        split_key: column name to split on (e.g., 'patient_nbr')
        test_size: fraction of unique patients held out for the test set
        val_size: fraction of the *remaining* (non-test) patients held out for
            early-stopping validation
        random_state: seed

    Returns:
        (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    unique_keys = X[split_key].unique()
    rng = np.random.RandomState(random_state)
    shuffled_keys = rng.permutation(unique_keys)

    n_test = int(len(shuffled_keys) * test_size)
    test_keys = shuffled_keys[:n_test]
    remaining_keys = shuffled_keys[n_test:]

    n_val = int(len(remaining_keys) * val_size)
    val_keys = remaining_keys[:n_val]
    train_keys = remaining_keys[n_val:]

    test_mask = X[split_key].isin(test_keys)
    val_mask = X[split_key].isin(val_keys)
    train_mask = X[split_key].isin(train_keys)

    X_train = X[train_mask].drop(columns=[split_key])
    X_val = X[val_mask].drop(columns=[split_key])
    X_test = X[test_mask].drop(columns=[split_key])
    y_train = y[train_mask]
    y_val = y[val_mask]
    y_test = y[test_mask]

    print(f"Train: {len(y_train)} rows, Val: {len(y_val)} rows, Test: {len(y_test)} rows")
    print(f"Train label dist: {y_train.value_counts().to_dict()}")
    print(f"Val label dist: {y_val.value_counts().to_dict()}")
    print(f"Test label dist: {y_test.value_counts().to_dict()}")

    return X_train, X_val, X_test, y_train, y_val, y_test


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


def train_lightgbm(X_train, y_train, X_val, y_val, X_test, y_test, params: dict = None):
    """
    Train LightGBM with class weight for imbalance.

    Early stopping is monitored on a held-out VALIDATION split (patients carved
    out of the training set by prepare_data_no_leakage), never on the test
    split. Early-stopping on the test set leaks test information into model
    selection (choosing the best boosting round) and makes the final metric
    optimistically biased.
    """
    if params is None:
        params = {
            "objective": "binary",          # binary classification; LightGBM defaults to
                                             # regression without this, so is_unbalance is
                                             # silently ignored and predict() returns raw
                                             # scores instead of probabilities
            "metric": "average_precision",  # PR-AUC-style metric, matches the imbalanced task
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": 10,
            "min_child_samples": 20,
            "reg_lambda": 1.0,
            "is_unbalance": True,  # Handle class imbalance (only meaningful for binary objective)
        }

    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    model = lgb.train(
        params,
        train_data,
        num_boost_round=300,
        valid_sets=[val_data],
        valid_names=["validation"],
        callbacks=[
            lgb.early_stopping(50),
            lgb.log_evaluation(period=50),
        ],
    )

    y_pred_proba = model.predict(X_test)
    metrics = compute_metrics(y_test.values, y_pred_proba)

    print(f"LightGBM: PR-AUC={metrics['pr_auc']:.3f}, ROC-AUC={metrics['roc_auc']:.3f}")
    return model, metrics, y_pred_proba


def compare_models(X_train, y_train, X_val, y_val, X_test, y_test):
    """Train baselines and return results."""
    results = {}

    # Logistic regression (no early stopping, so no validation split needed)
    lr_model, lr_metrics, lr_pred = train_logistic_regression(X_train, y_train, X_test, y_test)
    results["logistic_regression"] = {"model": lr_model, "metrics": lr_metrics, "pred": lr_pred}

    # LightGBM (early-stops on the validation split, final metrics from test)
    lgb_model, lgb_metrics, lgb_pred = train_lightgbm(X_train, y_train, X_val, y_val, X_test, y_test)
    results["lightgbm"] = {"model": lgb_model, "metrics": lgb_metrics, "pred": lgb_pred}

    return results

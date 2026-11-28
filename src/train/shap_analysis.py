"""SHAP analysis: global and local feature importance."""

import numpy as np
import shap
import matplotlib.pyplot as plt


def compute_shap_values(model, X_test: np.ndarray):
    """
    Compute SHAP values using TreeExplainer (for LightGBM/XGBoost).

    Args:
        model: trained LightGBM or XGBoost model
        X_test: test features

    Returns:
        SHAP explainer and values
    """
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        # For binary classification, shap_values is a list [neg_class, pos_class]
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
    except Exception as e:
        print(f"TreeExplainer failed: {e}. Falling back to KernelExplainer.")
        explainer = shap.KernelExplainer(lambda x: model.predict_proba(x)[:, 1], X_test[:100])
        shap_values = explainer.shap_values(X_test)

    return explainer, shap_values


def plot_shap_summary(explainer, shap_values, X_test: np.ndarray, feature_names: list):
    """Plot SHAP summary (mean |SHAP|) and dependence."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Summary plot (bar)
    ax = axes[0]
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, plot_type="bar", show=False)
    ax.set_title("SHAP feature importance (mean |SHAP|)")

    # Summary plot (scatter, top 10 features)
    ax = axes[1]
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False, max_display=10)
    ax.set_title("SHAP summary plot (top 10)")

    plt.tight_layout()
    return fig


def plot_shap_waterfall(explainer, shap_values, X_test: np.ndarray, feature_names: list, instance_idx: int = 0):
    """Plot SHAP waterfall for a single instance (local explanation)."""
    fig = plt.figure()
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values[instance_idx],
            base_values=explainer.expected_value,
            data=X_test[instance_idx],
            feature_names=feature_names,
        ),
        show=False
    )
    plt.title(f"SHAP waterfall for instance {instance_idx}")
    return fig

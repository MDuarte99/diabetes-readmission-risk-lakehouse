"""Model promotion: challenger -> champion if performance improves."""

import mlflow


def promote_challenger_to_champion(
    catalog: str,
    schema: str,
    model_name: str,
    metric: str = "pr_auc",
    min_improvement: float = 0.01,
):
    """
    Compare challenger vs champion on given metric. Promote if challenger wins.

    Args:
        catalog: UC catalog
        schema: UC schema
        model_name: UC model name (without prefix)
        metric: metric to compare (e.g., "pr_auc")
        min_improvement: challenger must beat champion by at least this much

    Returns:
        bool: True if promoted, False otherwise
    """
    uc_model_name = f"{catalog}.{schema}.{model_name}"
    client = mlflow.tracking.MlflowClient()

    try:
        # Get champion metrics
        champion_version = client.get_model_version_by_alias(uc_model_name, "champion")
        champion_run_id = champion_version.run_id
        champion_run = client.get_run(champion_run_id)
        champion_metric = champion_run.data.metrics.get(metric)

        if champion_metric is None:
            print(f"⚠ Champion has no {metric}. Skipping promotion.")
            return False

        print(f"Champion v{champion_version.version}: {metric}={champion_metric:.4f}")
    except Exception as e:
        print(f"⚠ No champion found. {e}. Challenger becomes first champion.")
        # Promote challenger to champion (first run)
        try:
            challenger_version = client.get_model_version_by_alias(uc_model_name, "challenger")
            mlflow.set_registered_model_alias(uc_model_name, "champion", challenger_version.version)
            print(f"✓ Promoted v{challenger_version.version} to champion (first model).")
            return True
        except:
            print("✗ No challenger found either.")
            return False

    # Get challenger metrics
    try:
        challenger_version = client.get_model_version_by_alias(uc_model_name, "challenger")
        challenger_run_id = challenger_version.run_id
        challenger_run = client.get_run(challenger_run_id)
        challenger_metric = challenger_run.data.metrics.get(metric)

        if challenger_metric is None:
            print(f"⚠ Challenger has no {metric}. Skipping promotion.")
            return False

        print(f"Challenger v{challenger_version.version}: {metric}={challenger_metric:.4f}")
    except Exception as e:
        print(f"⚠ No challenger found: {e}")
        return False

    # Compare
    improvement = challenger_metric - champion_metric
    print(f"Improvement: {improvement:.4f} (threshold: {min_improvement:.4f})")

    if improvement >= min_improvement:
        mlflow.set_registered_model_alias(uc_model_name, "champion", challenger_version.version)
        print(f"✓ Promoted challenger v{challenger_version.version} to champion!")
        return True
    else:
        print(f"✗ Challenger did not improve enough. Keeping champion.")
        return False


import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest


def detect_unusual_expenses(expenses_df):
    """
    Detect unusually high expenses using:
    1. IQR-based statistical analysis
    2. Isolation Forest (when enough data exists)

    Returns a DataFrame with two additional columns:
    - is_unusual
    - detection_reason
    """

    # Work by position: concatenated DataFrames can contain duplicate labels.
    original_index = expenses_df.index
    result = expenses_df.copy().reset_index(drop=True)

    result["is_unusual"] = False
    result["detection_reason"] = ""

    if result.empty:
        result.index = original_index
        return result

    result["amount"] = pd.to_numeric(
        result["amount"],
        errors="coerce"
    )

    valid = result[
        result["amount"].notna()
        & np.isfinite(result["amount"])
        & (result["amount"] > 0)
    ].copy()

    if valid.empty:
        result.index = original_index
        return result

    valid["category"] = valid["category"].fillna("Other")

    # ----------------------------------
    # METHOD 1: IQR STATISTICAL DETECTION
    # ----------------------------------

    for category, group in valid.groupby("category"):

        # Require sufficient category history
        if len(group) < 8:
            continue

        q1 = group["amount"].quantile(0.25)
        q3 = group["amount"].quantile(0.75)

        iqr = q3 - q1
        median = group["amount"].median()

        # Conservative upper threshold
        threshold = max(
            q3 + 1.5 * iqr,
            median * 1.75
        )

        flagged_indices = group.index[
            group["amount"] > threshold
        ]

        result.loc[
            flagged_indices, "is_unusual"
        ] = True

        result.loc[
            flagged_indices, "detection_reason"
        ] = f"Higher than typical {category} spending"

    # ----------------------------------
    # METHOD 2: ISOLATION FOREST
    # ----------------------------------

    if len(valid) >= 50:

        # Encode expense categories
        features = pd.get_dummies(
            valid["category"],
            prefix="category",
            dtype=float
        )

        # Log transform reduces amount skew
        features["log_amount"] = np.log1p(
            valid["amount"]
        )

        model = IsolationForest(
            n_estimators=150,
            contamination=0.05,
            random_state=42
        )

        predictions = model.fit_predict(features)

        category_stats = valid.groupby(
            "category"
        )["amount"].agg(["count", "median"])

        overall_median = valid["amount"].median()

        for idx, prediction in zip(
            valid.index, predictions
        ):

            if prediction != -1:
                continue

            # Already flagged by statistical rule
            if result.at[idx, "is_unusual"]:
                continue

            category = valid.at[idx, "category"]

            stats = category_stats.loc[category]

            if stats["count"] >= 5:
                typical_amount = stats["median"]
            else:
                typical_amount = overall_median

            amount = valid.at[idx, "amount"]

            # Only alert on unusually HIGH values
            if amount > typical_amount * 2:

                result.at[idx, "is_unusual"] = True

                result.at[
                    idx, "detection_reason"
                ] = "ML detected unusually high spending"

    result.index = original_index
    return result

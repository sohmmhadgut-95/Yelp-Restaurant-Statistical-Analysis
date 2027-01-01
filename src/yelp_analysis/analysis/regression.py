"""Associational regression modeling of Yelp restaurant star ratings.

IMPORTANT: Yelp star ratings are user-generated aggregates influenced by reviewer
selection bias, cuisine norms, and platform tenure. These models describe *associations*
between business metadata and observed ratings—they do NOT measure objective quality.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from yelp_analysis.data.cleaning import BOOLEAN_ATTRIBUTE_MAP, parse_category_tokens
from yelp_analysis.utils.config import DEFAULT_RANDOM_SEED, GENERIC_CATEGORY_TOKENS
from yelp_analysis.utils.logging_utils import get_logger

logger = get_logger("analysis.regression")


def _build_feature_matrix(
    restaurants: pd.DataFrame, max_categories: int = 12, max_states: int = 15
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Construct leak-free feature matrix X and target y ('stars')."""
    working = restaurants.dropna(subset=["stars"]).copy()
    y = pd.to_numeric(working["stars"], errors="coerce")

    features = pd.DataFrame(index=working.index)
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []

    if "log_review_count" in working.columns:
        features["log_review_count"] = pd.to_numeric(
            working["log_review_count"], errors="coerce"
        )
        numeric_cols.append("log_review_count")
    elif "review_count" in working.columns:
        rc = pd.to_numeric(working["review_count"], errors="coerce")
        features["log_review_count"] = np.log1p(rc.clip(lower=0))
        numeric_cols.append("log_review_count")

    for num_col in ("is_open", "price_range", "category_count", "hours_days_listed"):
        if num_col in working.columns:
            col_series = pd.to_numeric(working[num_col], errors="coerce")
            if col_series.notna().sum() >= 10 and col_series.nunique(dropna=True) > 1:
                features[num_col] = col_series
                numeric_cols.append(num_col)

    for attr_col in BOOLEAN_ATTRIBUTE_MAP.values():
        if attr_col in working.columns:
            col_series = pd.to_numeric(working[attr_col], errors="coerce")
            if col_series.notna().sum() >= 10 and col_series.nunique(dropna=True) > 1:
                features[attr_col] = col_series
                numeric_cols.append(attr_col)

    if "state" in working.columns and working["state"].notna().any():
        top_states = working["state"].value_counts().head(max_states).index
        features["state_grouped"] = working["state"].where(
            working["state"].isin(top_states), "OTHER"
        ).fillna("MISSING")
        categorical_cols.append("state_grouped")

    if "categories" in working.columns:
        token_sets = working["categories"].map(
            lambda v: {
                t for t in parse_category_tokens(v) if t.lower() not in GENERIC_CATEGORY_TOKENS
            }
        )
        counts: dict[str, int] = {}
        for toks in token_sets:
            for tok in toks:
                counts[tok] = counts.get(tok, 0) + 1
        top_cats = [
            cat for cat, _ in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        ][:max_categories]
        for cat in top_cats:
            safe = "".join(ch.lower() if ch.isalnum() else "_" for ch in cat).strip("_")
            col_name = f"cat_{safe}"
            features[col_name] = token_sets.map(lambda s, c=cat: 1.0 if c in s else 0.0)
            numeric_cols.append(col_name)

    return features, y, numeric_cols, categorical_cols


def run_rating_regression(
    restaurants: pd.DataFrame,
    random_seed: int = DEFAULT_RANDOM_SEED,
    cv_folds: int = 5,
    test_size: float = 0.2,
    max_rows: int | None = None,
) -> dict[str, Any] | None:
    """Train and compare baseline, Ridge, Decision Tree, and Random Forest regressors.

    Returns model comparison metrics, feature importances, and test-set predictions
    for diagnostic plotting. Gracefully returns ``None`` if scikit-learn is unavailable
    or there are insufficient observations.
    """
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.dummy import DummyRegressor
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import Ridge
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        from sklearn.model_selection import KFold, cross_validate, train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        from sklearn.tree import DecisionTreeRegressor
    except ImportError:
        logger.warning(
            "scikit-learn is not installed; skipping regression modeling. "
            "Install with: pip install scikit-learn"
        )
        return None

    data = restaurants
    if max_rows is not None and len(data) > max_rows:
        data = data.sample(n=max_rows, random_state=random_seed)

    X, y, num_cols, cat_cols = _build_feature_matrix(data)
    if len(X) < 50 or (not num_cols and not cat_cols):
        logger.warning(
            "Insufficient rows (%d) or features (%d) for regression modeling.",
            len(X),
            len(num_cols) + len(cat_cols),
        )
        return None

    effective_cv = min(cv_folds, max(2, len(X) // 10))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed
    )

    transformers = []
    if num_cols:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    cv = KFold(n_splits=effective_cv, shuffle=True, random_state=random_seed)

    models = {
        "Baseline (Mean)": DummyRegressor(strategy="mean"),
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=6, min_samples_leaf=10, random_state=random_seed
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=random_seed,
        ),
    }

    rows = []
    fitted_pipelines: dict[str, Pipeline] = {}
    predictions: dict[str, np.ndarray] = {}

    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "r2": "r2",
                "rmse": "neg_root_mean_squared_error",
                "mae": "neg_mean_absolute_error",
            },
            n_jobs=1,
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        fitted_pipelines[name] = pipe
        predictions[name] = y_pred

        test_r2 = float(r2_score(y_test, y_pred))
        test_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        test_mae = float(mean_absolute_error(y_test, y_pred))

        # Adjusted R^2 reported on the test set using transformed predictor count.
        n_test = len(y_test)
        p_features = pipe.named_steps["preprocess"].transform(X_test[:1]).shape[1]
        adj_r2 = (
            float(1.0 - (1.0 - test_r2) * (n_test - 1) / (n_test - p_features - 1))
            if n_test > p_features + 1
            else float("nan")
        )

        rows.append(
            {
                "Model": name,
                "CV_R2_Mean": float(cv_scores["test_r2"].mean()),
                "CV_R2_Std": float(cv_scores["test_r2"].std()),
                "CV_RMSE_Mean": float(-cv_scores["test_rmse"].mean()),
                "CV_MAE_Mean": float(-cv_scores["test_mae"].mean()),
                "Test_R2": test_r2,
                "Test_Adjusted_R2": adj_r2,
                "Test_RMSE": test_rmse,
                "Test_MAE": test_mae,
                "Train_Rows": int(len(X_train)),
                "Test_Rows": int(n_test),
                "Features": int(p_features),
            }
        )

    metrics_df = pd.DataFrame(rows).sort_values("Test_R2", ascending=False).reset_index(drop=True)

    # Extract Random Forest feature importances (labeled with original/one-hot feature names).
    rf_pipe = fitted_pipelines["Random Forest"]
    feature_names = rf_pipe.named_steps["preprocess"].get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]
    rf_importances = rf_pipe.named_steps["model"].feature_importances_
    importance_df = (
        pd.DataFrame({"feature": clean_names, "importance": rf_importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    best_model = str(metrics_df.iloc[0]["Model"])
    best_pred = predictions[best_model]
    diagnostics_df = pd.DataFrame(
        {
            "actual": y_test.to_numpy(),
            "predicted": best_pred,
            "residual": y_test.to_numpy() - best_pred,
        }
    )

    return {
        "metrics": metrics_df,
        "feature_importance": importance_df,
        "diagnostics": diagnostics_df,
        "best_model": best_model,
        "note": (
            "Predictors are business metadata only (no review text/target leakage). "
            "Models capture associations with user-generated Yelp ratings, not objective quality."
        ),
    }

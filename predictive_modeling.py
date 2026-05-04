"""
Luxury Client Experience Predictive Analytics & AI Roadmap
Step 3: Predictive Modeling

Run:
    python3 predictive_modeling.py

Input:
    data/luxury_client_data_segmented.csv

Outputs:
    data/luxury_client_model_scored.csv
    data/model_feature_importance.csv
"""

from __future__ import annotations

import os
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


INPUT_FILE = "data/luxury_client_data_segmented.csv"
SCORED_OUTPUT_FILE = "data/luxury_client_model_scored.csv"
FEATURE_IMPORTANCE_FILE = "data/model_feature_importance.csv"

TARGET = "repeat_purchase_90d"
RANDOM_SEED = 42


def load_data() -> pd.DataFrame:
    """Load segmented luxury client dataset."""

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Could not find {INPUT_FILE}. Run client_segmentation.py first."
        )

    return pd.read_csv(INPUT_FILE)


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Prepare feature matrix and target vector."""

    numeric_features = [
        "last_purchase_days",
        "purchase_frequency_12m",
        "total_spend_12m",
        "lifetime_spend",
        "relationship_tenure_years",
        "high_value_client_flag",
        "client_value_score",
        "average_order_value",
        "categories_purchased",
        "boutique_visits_12m",
        "online_visits_90d",
        "appointment_count_12m",
        "clienteling_touchpoints_90d",
        "email_open_rate",
        "event_attendance_12m",
        "advisor_follow_up_flag",
        "recency_score",
        "frequency_score",
        "monetary_score",
        "rfm_score",
        "engagement_score",
    ]

    categorical_features = [
        "age_group",
        "city",
        "client_tier",
        "preferred_channel",
        "acquisition_channel",
        "primary_division",
        "strategic_division_opportunity",
        "client_segment",
    ]

    feature_columns = numeric_features + categorical_features

    X = df[feature_columns].copy()
    y = df[TARGET].copy()

    return X, y, numeric_features, categorical_features


def create_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Create preprocessing pipeline for numeric and categorical variables."""

    numeric_transformer = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor


def get_feature_names(
    model_pipeline: Pipeline,
    numeric_features: list[str],
    categorical_features: list[str],
) -> list[str]:
    """Get readable feature names after preprocessing."""

    onehot = (
        model_pipeline.named_steps["preprocessor"]
        .named_transformers_["categorical"]
        .named_steps["onehot"]
    )

    categorical_feature_names = list(
        onehot.get_feature_names_out(categorical_features)
    )

    return numeric_features + categorical_feature_names


def assign_model_priority(row: pd.Series) -> str:
    """
    Assign business-friendly priority groups.

    The model predicts repeat-purchase probability.
    Priority combines model probability with client value, VIP status,
    lifetime spend, and strategic division opportunity.
    """

    probability = row["predicted_repeat_purchase_probability"]
    client_tier = row["client_tier"]
    lifetime_spend = row["lifetime_spend"]
    total_spend = row["total_spend_12m"]
    high_value_flag = row["high_value_client_flag"]
    strategic_opportunity = row["strategic_division_opportunity"]
    segment = row["client_segment"]

    # Most selective group: true luxury high-touch priority.
    if (
        client_tier in ["VIP", "Top Client"]
        and high_value_flag == 1
        and probability >= 0.70
    ):
        return "Top Priority"

    # At-risk VIPs may not have the highest probability but are still urgent.
    if segment == "At-Risk VIP" and lifetime_spend >= 40000:
        return "Top Priority"

    # Strong opportunity group.
    if (
        client_tier in ["High Potential", "VIP", "Top Client"]
        and probability >= 0.60
    ):
        return "High Priority"

    if (
        strategic_opportunity == "High Strategic Value"
        and lifetime_spend >= 25000
        and probability >= 0.55
    ):
        return "High Priority"

    if total_spend >= 25000 and probability >= 0.55:
        return "High Priority"

    if probability >= 0.40:
        return "Medium Priority"

    return "Low Priority"


def main() -> None:
    df = load_data()

    X, y, numeric_features, categorical_features = build_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    logistic_model = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor(numeric_features, categorical_features)),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )

    random_forest_model = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor(numeric_features, categorical_features)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=8,
                    min_samples_leaf=20,
                    random_state=RANDOM_SEED,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    models = {
        "Logistic Regression": logistic_model,
        "Random Forest": random_forest_model,
    }

    results = {}

    print("Model Evaluation")
    print("=" * 60)

    for model_name, model_pipeline in models.items():
        model_pipeline.fit(X_train, y_train)

        y_pred = model_pipeline.predict(X_test)
        y_prob = model_pipeline.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, y_prob)
        accuracy = accuracy_score(y_test, y_pred)

        results[model_name] = {
            "pipeline": model_pipeline,
            "auc": auc,
            "accuracy": accuracy,
        }

        print(f"\n{model_name}")
        print("-" * 60)
        print(f"AUC: {auc:.3f}")
        print(f"Accuracy: {accuracy:.3f}")
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        print("Classification Report:")
        print(classification_report(y_test, y_pred))

    best_model_name = max(results, key=lambda name: results[name]["auc"])
    best_model = results[best_model_name]["pipeline"]

    print("\nBest Model")
    print("=" * 60)
    print(f"{best_model_name} selected based on highest AUC.")

    # Score the full dataset.
    df["predicted_repeat_purchase_probability"] = best_model.predict_proba(X)[:, 1]
    df["predicted_repeat_purchase_probability"] = (
        df["predicted_repeat_purchase_probability"].round(4)
    )

    # Business priority is not only model score.
    # It combines predicted probability with VIP/value/strategic opportunity logic.
    df["model_priority_group"] = df.apply(assign_model_priority, axis=1)

    df.to_csv(SCORED_OUTPUT_FILE, index=False)

    print(f"\nCreated scored dataset: {SCORED_OUTPUT_FILE}")

    # Use Random Forest for a business-friendly feature importance view.
    rf_model = results["Random Forest"]["pipeline"]
    feature_names = get_feature_names(rf_model, numeric_features, categorical_features)
    importances = rf_model.named_steps["model"].feature_importances_

    feature_importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances,
        }
    ).sort_values("importance", ascending=False)

    feature_importance.to_csv(FEATURE_IMPORTANCE_FILE, index=False)

    print(f"Created feature importance file: {FEATURE_IMPORTANCE_FILE}")

    print("\nTop 15 model drivers:")
    print(feature_importance.head(15).to_string(index=False))

    print("\nPriority group distribution:")
    print(df["model_priority_group"].value_counts(normalize=True).round(3))

    print("\nPriority group count:")
    print(df["model_priority_group"].value_counts())

    print("\nAverage lifetime spend by priority group:")
    print(
        df.groupby("model_priority_group")["lifetime_spend"]
        .mean()
        .sort_values(ascending=False)
        .round(2)
    )


if __name__ == "__main__":
    main()

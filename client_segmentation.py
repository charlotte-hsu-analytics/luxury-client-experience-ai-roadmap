"""
Luxury Client Experience Predictive Analytics & AI Roadmap
Step 2: Client Segmentation

Run:
    python client_segmentation.py

Input:
    data/luxury_client_data.csv

Output:
    data/luxury_client_data_segmented.csv
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd


INPUT_FILE = "data/luxury_client_data.csv"
OUTPUT_FILE = "data/luxury_client_data_segmented.csv"


def assign_rfm_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create RFM scores:
    - Recency: fewer days since last purchase is better
    - Frequency: more purchases is better
    - Monetary: higher spend is better
    """

    df = df.copy()

    df["recency_score"] = pd.qcut(
        df["last_purchase_days"].rank(method="first", ascending=False),
        q=5,
        labels=[1, 2, 3, 4, 5],
    ).astype(int)

    df["frequency_score"] = pd.qcut(
        df["purchase_frequency_12m"].rank(method="first"),
        q=5,
        labels=[1, 2, 3, 4, 5],
    ).astype(int)

    df["monetary_score"] = pd.qcut(
        df["total_spend_12m"].rank(method="first"),
        q=5,
        labels=[1, 2, 3, 4, 5],
    ).astype(int)

    df["rfm_score"] = (
        df["recency_score"] + df["frequency_score"] + df["monetary_score"]
    )

    return df


def add_engagement_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a business-rule engagement score based on boutique, digital,
    event, and advisor engagement behavior.
    """

    df = df.copy()

    engagement_components = [
        "boutique_visits_12m",
        "online_visits_90d",
        "appointment_count_12m",
        "clienteling_touchpoints_90d",
        "email_open_rate",
        "event_attendance_12m",
        "advisor_follow_up_flag",
    ]

    for col in engagement_components:
        min_value = df[col].min()
        max_value = df[col].max()

        if max_value == min_value:
            df[f"{col}_scaled"] = 0
        else:
            df[f"{col}_scaled"] = (df[col] - min_value) / (max_value - min_value)

    df["engagement_score"] = (
        0.18 * df["boutique_visits_12m_scaled"]
        + 0.14 * df["online_visits_90d_scaled"]
        + 0.18 * df["appointment_count_12m_scaled"]
        + 0.20 * df["clienteling_touchpoints_90d_scaled"]
        + 0.12 * df["email_open_rate_scaled"]
        + 0.10 * df["event_attendance_12m_scaled"]
        + 0.08 * df["advisor_follow_up_flag_scaled"]
    )

    df["engagement_score"] = np.round(df["engagement_score"] * 100, 1)

    scaled_cols = [f"{col}_scaled" for col in engagement_components]
    df = df.drop(columns=scaled_cols)

    return df


def assign_client_segment(row: pd.Series) -> str:
    """
    Assign a business-friendly luxury client segment.
    More specific high-value segments are assigned first.
    """

    if (
        row["client_tier"] in ["VIP", "Top Client"]
        and row["last_purchase_days"] <= 90
        and row["purchase_frequency_12m"] >= 4
    ):
        return "VIP Loyalist"

    if (
        row["client_tier"] in ["VIP", "Top Client"]
        and row["last_purchase_days"] > 120
    ):
        return "At-Risk VIP"

    if (
        row["primary_division"] == "Watches & Fine Jewelry"
        and row["total_spend_12m"] >= 5000
        and row["appointment_count_12m"] >= 1
    ):
        return "WFJ Opportunity Client"

    if (
        row["client_tier"] == "High Potential"
        and row["engagement_score"] >= 35
        and row["last_purchase_days"] <= 120
    ):
        return "High-Potential Client"

    if (
        row["primary_division"] == "Fragrance & Beauty"
        and row["online_visits_90d"] >= 8
        and row["email_open_rate"] >= 0.35
    ):
        return "Beauty-First Client"

    if (
        row["primary_division"] == "Fashion"
        and row["boutique_visits_12m"] >= 2
        and row["total_spend_12m"] >= 3000
    ):
        return "Fashion-First Client"

    if row["client_tier"] == "New" and row["purchase_frequency_12m"] <= 1:
        return "New Client"

    if row["engagement_score"] < 15 and row["last_purchase_days"] > 150:
        return "Low-Engagement Client"

    return "Core Client"


def add_recommended_action(df: pd.DataFrame) -> pd.DataFrame:
    """Map each segment to a next-best-action recommendation."""

    df = df.copy()

    action_map = {
        "VIP Loyalist": "Invite to private preview, exclusive appointment, or high-touch boutique experience.",
        "At-Risk VIP": "Prioritize advisor outreach with personalized re-engagement and relationship-building message.",
        "WFJ Opportunity Client": "Recommend Watches & Fine Jewelry advisor follow-up and appointment-based consultation.",
        "High-Potential Client": "Invite to boutique appointment or curated cross-category discovery journey.",
        "Beauty-First Client": "Target with fragrance, skincare, or beauty launch campaign; encourage boutique discovery.",
        "Fashion-First Client": "Recommend styling appointment, new collection preview, or category expansion outreach.",
        "New Client": "Enroll in welcome journey with brand story, service introduction, and first follow-up touchpoint.",
        "Low-Engagement Client": "Use low-pressure digital reactivation campaign before assigning high-touch advisor effort.",
        "Core Client": "Maintain regular lifecycle communication and monitor for upgrade or churn signals.",
    }

    df["recommended_action"] = df["client_segment"].map(action_map)

    return df


def main() -> None:
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Could not find {INPUT_FILE}. Run luxury_client_data_simulation.py first."
        )

    df = pd.read_csv(INPUT_FILE)

    df = assign_rfm_scores(df)
    df = add_engagement_score(df)
    df["client_segment"] = df.apply(assign_client_segment, axis=1)
    df = add_recommended_action(df)

    df.to_csv(OUTPUT_FILE, index=False)

    print(f"Created segmented dataset: {OUTPUT_FILE}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns):,}")

    print("\nClient segment distribution:")
    print(df["client_segment"].value_counts(normalize=True).round(3))

    print("\nAverage total spend by segment:")
    print(
        df.groupby("client_segment")["total_spend_12m"]
        .mean()
        .sort_values(ascending=False)
        .round(2)
    )


if __name__ == "__main__":
    main()

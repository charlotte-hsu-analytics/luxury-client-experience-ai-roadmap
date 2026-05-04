"""
Luxury Client Experience Predictive Analytics & AI Roadmap
Step 4: Next Best Action Recommendations

Run:
    python3 next_best_action.py

Input:
    data/luxury_client_model_scored.csv

Output:
    data/luxury_client_next_best_action.csv
"""

from __future__ import annotations

import os
import pandas as pd


INPUT_FILE = "data/luxury_client_model_scored.csv"
OUTPUT_FILE = "data/luxury_client_next_best_action.csv"


def assign_next_best_action(row: pd.Series) -> str:
    """Assign a clienteling recommendation based on segment, model priority, and behavior."""

    segment = row["client_segment"]
    priority = row["model_priority_group"]
    probability = row["predicted_repeat_purchase_probability"]
    division = row["primary_division"]

    if segment == "At-Risk VIP":
        return "At-Risk VIP Re-Engagement"

    if segment == "VIP Loyalist" and priority in ["High Priority", "Top Priority"]:
        return "Private Preview Invitation"

    if segment == "WFJ Opportunity Client":
        return "WFJ Advisor Follow-Up"

    if division == "Watches & Fine Jewelry" and probability >= 0.60:
        return "WFJ Appointment Outreach"

    if segment == "Beauty-First Client" and priority in ["High Priority", "Top Priority"]:
        return "Beauty Launch Campaign"

    if segment == "Fashion-First Client" and priority in ["High Priority", "Top Priority"]:
        return "Fashion Styling Appointment"

    if segment == "High-Potential Client":
        return "Boutique Appointment Outreach"

    if segment == "New Client":
        return "Welcome Journey"

    if segment == "Low-Engagement Client":
        return "Digital Reactivation"

    if priority == "Top Priority":
        return "High-Touch Clienteling Outreach"

    if priority == "High Priority":
        return "Personalized Product Discovery"

    if priority == "Medium Priority":
        return "Lifecycle Nurture Campaign"

    return "Low-Touch Brand Engagement"


def assign_action_rationale(row: pd.Series) -> str:
    """Create a plain-English explanation for the recommended action."""

    segment = row["client_segment"]
    probability = row["predicted_repeat_purchase_probability"]
    priority = row["model_priority_group"]
    division = row["primary_division"]
    rfm = row["rfm_score"]
    engagement = row["engagement_score"]

    return (
        f"{segment} in {division} with {priority.lower()} model ranking, "
        f"{probability:.1%} predicted repeat-purchase probability, "
        f"RFM score of {rfm}, and engagement score of {engagement}."
    )


def assign_outreach_channel(row: pd.Series) -> str:
    """Recommend the best outreach channel."""

    action = row["next_best_action"]
    preferred_channel = row["preferred_channel"]

    if action in [
        "Private Preview Invitation",
        "At-Risk VIP Re-Engagement",
        "WFJ Advisor Follow-Up",
        "WFJ Appointment Outreach",
        "Fashion Styling Appointment",
        "Boutique Appointment Outreach",
        "High-Touch Clienteling Outreach",
    ]:
        return "Client Advisor / Boutique"

    if action in [
        "Beauty Launch Campaign",
        "Welcome Journey",
        "Digital Reactivation",
        "Lifecycle Nurture Campaign",
        "Low-Touch Brand Engagement",
    ]:
        return "Email / Digital"

    if preferred_channel == "Omnichannel":
        return "Omnichannel"

    return preferred_channel


def assign_business_priority(row: pd.Series) -> str:
    """Translate model priority into an operational action priority."""

    action = row["next_best_action"]
    priority = row["model_priority_group"]

    if action in ["At-Risk VIP Re-Engagement", "Private Preview Invitation", "WFJ Advisor Follow-Up"]:
        return "Immediate"

    if priority == "Top Priority":
        return "Immediate"

    if priority == "High Priority":
        return "This Week"

    if priority == "Medium Priority":
        return "This Month"

    return "Monitor"


def main() -> None:
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Could not find {INPUT_FILE}. Run predictive_modeling.py first."
        )

    df = pd.read_csv(INPUT_FILE)

    df["next_best_action"] = df.apply(assign_next_best_action, axis=1)
    df["action_rationale"] = df.apply(assign_action_rationale, axis=1)
    df["recommended_outreach_channel"] = df.apply(assign_outreach_channel, axis=1)
    df["business_priority"] = df.apply(assign_business_priority, axis=1)

    df.to_csv(OUTPUT_FILE, index=False)

    print(f"Created next-best-action dataset: {OUTPUT_FILE}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns):,}")

    print("\nNext-best-action distribution:")
    print(df["next_best_action"].value_counts(normalize=True).round(3))

    print("\nBusiness priority distribution:")
    print(df["business_priority"].value_counts(normalize=True).round(3))

    print("\nAverage predicted repeat-purchase probability by action:")
    print(
        df.groupby("next_best_action")["predicted_repeat_purchase_probability"]
        .mean()
        .sort_values(ascending=False)
        .round(3)
    )


if __name__ == "__main__":
    main()

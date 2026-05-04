"""
Luxury Client Experience Predictive Analytics & AI Roadmap
Step 1: Generate Simulated Luxury Client Data

Run:
    python3 luxury_client_data_simulation.py

Output:
    data/luxury_client_data.csv
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd


RANDOM_SEED = 42
N_CLIENTS = 5000
OUTPUT_DIR = "data"
OUTPUT_FILE = "luxury_client_data.csv"

np.random.seed(RANDOM_SEED)


def weighted_choice(options: list[str], probabilities: list[float], size: int) -> np.ndarray:
    """Return weighted random choices."""
    return np.random.choice(options, size=size, p=probabilities)


def generate_luxury_client_data(n_clients: int = N_CLIENTS) -> pd.DataFrame:
    """Generate a synthetic luxury client dataset."""

    client_ids = [f"C{str(i).zfill(6)}" for i in range(1, n_clients + 1)]

    age_group = weighted_choice(
        ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
        [0.08, 0.24, 0.28, 0.20, 0.14, 0.06],
        n_clients,
    )

    city = weighted_choice(
        [
            "New York",
            "Los Angeles",
            "Miami",
            "Chicago",
            "Dallas",
            "San Francisco",
            "Boston",
            "Washington DC",
        ],
        [0.30, 0.18, 0.14, 0.10, 0.09, 0.08, 0.06, 0.05],
        n_clients,
    )

    client_tier = weighted_choice(
        ["New", "Core", "High Potential", "VIP", "Top Client"],
        [0.28, 0.38, 0.20, 0.11, 0.03],
        n_clients,
    )

    preferred_channel = weighted_choice(
        ["Boutique", "Online", "Omnichannel"],
        [0.42, 0.32, 0.26],
        n_clients,
    )

    acquisition_channel = weighted_choice(
        [
            "Boutique Walk-In",
            "Online Search",
            "Social Media",
            "Event",
            "Referral",
            "Email Campaign",
        ],
        [0.28, 0.20, 0.16, 0.12, 0.14, 0.10],
        n_clients,
    )

    primary_division = weighted_choice(
        ["Fashion", "Fragrance & Beauty", "Watches & Fine Jewelry"],
        [0.34, 0.46, 0.20],
        n_clients,
    )

    tier_spend_multiplier = {
        "New": 0.55,
        "Core": 1.00,
        "High Potential": 1.55,
        "VIP": 2.80,
        "Top Client": 5.00,
    }

    division_aov_base = {
        "Fragrance & Beauty": 260,
        "Fashion": 4200,
        "Watches & Fine Jewelry": 8500,
    }

    base_aov = np.array([division_aov_base[d] for d in primary_division])
    tier_multiplier = np.array([tier_spend_multiplier[t] for t in client_tier])

    average_order_value = np.random.lognormal(
        mean=np.log(base_aov * tier_multiplier),
        sigma=0.45,
    )
    average_order_value = np.round(average_order_value, 2)

    purchase_frequency_12m = np.random.poisson(
        lam=np.select(
            [
                client_tier == "New",
                client_tier == "Core",
                client_tier == "High Potential",
                client_tier == "VIP",
                client_tier == "Top Client",
            ],
            [1.2, 2.2, 3.1, 4.8, 7.2],
            default=2.0,
        )
    )
    purchase_frequency_12m = np.maximum(purchase_frequency_12m, 0)

    total_spend_12m = np.round(average_order_value * purchase_frequency_12m, 2)

    # Relationship/value fields for luxury client prioritization.
    relationship_tenure_years = np.random.poisson(
        lam=np.select(
            [
                client_tier == "New",
                client_tier == "Core",
                client_tier == "High Potential",
                client_tier == "VIP",
                client_tier == "Top Client",
            ],
            [0.4, 2.0, 3.2, 5.5, 7.5],
            default=2.0,
        )
    )
    relationship_tenure_years = np.clip(relationship_tenure_years, 0, 15)

    lifetime_spend = total_spend_12m * np.select(
        [
            client_tier == "New",
            client_tier == "Core",
            client_tier == "High Potential",
            client_tier == "VIP",
            client_tier == "Top Client",
        ],
        [1.1, 2.5, 3.5, 5.5, 8.0],
        default=2.5,
    )

    lifetime_spend = lifetime_spend + np.random.normal(
        loc=0,
        scale=np.maximum(total_spend_12m * 0.20, 100),
        size=n_clients,
    )

    lifetime_spend = np.maximum(lifetime_spend, total_spend_12m)
    lifetime_spend = np.round(lifetime_spend, 2)

    high_value_client_flag = np.where(
        (client_tier == "VIP")
        | (client_tier == "Top Client")
        | (lifetime_spend >= 50000),
        1,
        0,
    )

    strategic_division_opportunity = np.where(
        primary_division == "Watches & Fine Jewelry",
        "High Strategic Value",
        np.where(
            primary_division == "Fashion",
            "Medium Strategic Value",
            "Scale Opportunity",
        ),
    )

    client_value_score = (
        0.35 * np.log1p(lifetime_spend)
        + 0.25 * np.log1p(total_spend_12m)
        + 0.20 * relationship_tenure_years
        + 0.20 * high_value_client_flag * 10
    )
    client_value_score = np.round(client_value_score, 2)

    last_purchase_days = np.random.gamma(
        shape=2.2,
        scale=np.select(
            [
                client_tier == "New",
                client_tier == "Core",
                client_tier == "High Potential",
                client_tier == "VIP",
                client_tier == "Top Client",
            ],
            [65, 55, 43, 35, 28],
            default=55,
        ),
    )
    last_purchase_days = np.clip(last_purchase_days, 1, 365).round().astype(int)

    categories_purchased = np.random.poisson(
        lam=np.select(
            [
                client_tier == "New",
                client_tier == "Core",
                client_tier == "High Potential",
                client_tier == "VIP",
                client_tier == "Top Client",
            ],
            [1.0, 1.5, 2.1, 3.0, 4.2],
            default=1.5,
        )
    )
    categories_purchased = np.clip(categories_purchased, 1, 6)

    boutique_visits_12m = np.random.poisson(
        lam=np.select(
            [
                preferred_channel == "Online",
                preferred_channel == "Boutique",
                preferred_channel == "Omnichannel",
            ],
            [0.8, 3.0, 4.2],
            default=2.0,
        )
        * tier_multiplier
    )
    boutique_visits_12m = np.clip(boutique_visits_12m, 0, 30)

    online_visits_90d = np.random.poisson(
        lam=np.select(
            [
                preferred_channel == "Boutique",
                preferred_channel == "Online",
                preferred_channel == "Omnichannel",
            ],
            [3.0, 9.0, 12.0],
            default=6.0,
        )
    )
    online_visits_90d = np.clip(online_visits_90d, 0, 80)

    appointment_count_12m = np.random.poisson(
        lam=np.select(
            [
                client_tier == "New",
                client_tier == "Core",
                client_tier == "High Potential",
                client_tier == "VIP",
                client_tier == "Top Client",
            ],
            [0.2, 0.6, 1.2, 2.4, 4.0],
            default=0.6,
        )
    )
    appointment_count_12m = np.clip(appointment_count_12m, 0, 12)

    clienteling_touchpoints_90d = np.random.poisson(
        lam=np.select(
            [
                client_tier == "New",
                client_tier == "Core",
                client_tier == "High Potential",
                client_tier == "VIP",
                client_tier == "Top Client",
            ],
            [0.5, 1.2, 2.2, 4.0, 6.5],
            default=1.0,
        )
    )
    clienteling_touchpoints_90d = np.clip(clienteling_touchpoints_90d, 0, 20)

    email_open_rate = np.random.beta(
        a=np.select(
            [
                client_tier == "New",
                client_tier == "Core",
                client_tier == "High Potential",
                client_tier == "VIP",
                client_tier == "Top Client",
            ],
            [2.0, 2.4, 3.0, 3.8, 4.2],
            default=2.4,
        ),
        b=4.2,
    )
    email_open_rate = np.round(email_open_rate, 3)

    event_attendance_12m = np.random.poisson(
        lam=np.select(
            [
                client_tier == "New",
                client_tier == "Core",
                client_tier == "High Potential",
                client_tier == "VIP",
                client_tier == "Top Client",
            ],
            [0.05, 0.15, 0.35, 0.90, 1.80],
            default=0.20,
        )
    )
    event_attendance_12m = np.clip(event_attendance_12m, 0, 8)

    advisor_follow_up_flag = np.random.binomial(
        1,
        p=np.select(
            [
                client_tier == "New",
                client_tier == "Core",
                client_tier == "High Potential",
                client_tier == "VIP",
                client_tier == "Top Client",
            ],
            [0.18, 0.28, 0.45, 0.68, 0.82],
            default=0.30,
        ),
    )

    # Create simulated repeat-purchase probability.
    # This represents the hidden business reality used to generate the target.
    log_spend = np.log1p(total_spend_12m)

    score = (
        -2.25
        - 0.010 * last_purchase_days
        + 0.280 * purchase_frequency_12m
        + 0.120 * categories_purchased
        + 0.090 * boutique_visits_12m
        + 0.035 * online_visits_90d
        + 0.220 * appointment_count_12m
        + 0.160 * clienteling_touchpoints_90d
        + 1.200 * email_open_rate
        + 0.250 * event_attendance_12m
        + 0.350 * advisor_follow_up_flag
        + 0.110 * log_spend
        + 0.040 * relationship_tenure_years
        + 0.020 * client_value_score
        + np.where(client_tier == "VIP", 0.35, 0)
        + np.where(client_tier == "Top Client", 0.65, 0)
        + np.where(preferred_channel == "Omnichannel", 0.25, 0)
    )

    repeat_purchase_probability_true = 1 / (1 + np.exp(-score))
    repeat_purchase_90d = np.random.binomial(1, repeat_purchase_probability_true)

    df = pd.DataFrame(
        {
            "client_id": client_ids,
            "age_group": age_group,
            "city": city,
            "client_tier": client_tier,
            "preferred_channel": preferred_channel,
            "acquisition_channel": acquisition_channel,
            "primary_division": primary_division,
            "last_purchase_days": last_purchase_days,
            "purchase_frequency_12m": purchase_frequency_12m,
            "total_spend_12m": total_spend_12m,
            "lifetime_spend": lifetime_spend,
            "relationship_tenure_years": relationship_tenure_years,
            "high_value_client_flag": high_value_client_flag,
            "strategic_division_opportunity": strategic_division_opportunity,
            "client_value_score": client_value_score,
            "average_order_value": average_order_value,
            "categories_purchased": categories_purchased,
            "boutique_visits_12m": boutique_visits_12m,
            "online_visits_90d": online_visits_90d,
            "appointment_count_12m": appointment_count_12m,
            "clienteling_touchpoints_90d": clienteling_touchpoints_90d,
            "email_open_rate": email_open_rate,
            "event_attendance_12m": event_attendance_12m,
            "advisor_follow_up_flag": advisor_follow_up_flag,
            "repeat_purchase_probability_true": np.round(
                repeat_purchase_probability_true, 4
            ),
            "repeat_purchase_90d": repeat_purchase_90d,
        }
    )

    return df


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = generate_luxury_client_data()
    output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
    df.to_csv(output_path, index=False)

    print(f"Created dataset: {output_path}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns):,}")

    print("\nRepeat purchase rate:")
    print(round(df["repeat_purchase_90d"].mean(), 3))

    print("\nClient tier distribution:")
    print(df["client_tier"].value_counts(normalize=True).round(3))

    print("\nPrimary division distribution:")
    print(df["primary_division"].value_counts(normalize=True).round(3))

    print("\nHigh value client rate:")
    print(round(df["high_value_client_flag"].mean(), 3))


if __name__ == "__main__":
    main()

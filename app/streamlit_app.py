"""
Luxury Client Experience Predictive Analytics & AI Roadmap
Streamlit Dashboard

Run from the main project folder:

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "luxury_client_next_best_action.csv"
FEATURE_IMPORTANCE_FILE = BASE_DIR / "data" / "model_feature_importance.csv"


st.set_page_config(
    page_title="Luxury Client Experience AI Roadmap",
    page_icon="✨",
    layout="wide",
)


@st.cache_data
def load_data() -> pd.DataFrame:
    """Load final next-best-action dataset."""

    if not DATA_FILE.exists():
        st.error(
            "Could not find data/luxury_client_next_best_action.csv. "
            "Please run the four pipeline scripts first."
        )
        st.stop()

    return pd.read_csv(DATA_FILE)


@st.cache_data
def load_feature_importance() -> pd.DataFrame:
    """Load model feature importance file."""

    if not FEATURE_IMPORTANCE_FILE.exists():
        return pd.DataFrame(columns=["feature", "importance"])

    return pd.read_csv(FEATURE_IMPORTANCE_FILE)


def horizontal_bar(
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    x_title: str,
    y_title: str,
    height: int = 420,
):
    """Create a clean horizontal bar chart for long labels."""

    fig = px.bar(
        data,
        x=x_col,
        y=y_col,
        orientation="h",
        text=x_col,
    )

    fig.update_layout(
        xaxis_title=x_title,
        yaxis_title=y_title,
        height=height,
        margin=dict(l=20, r=40, t=20, b=20),
        yaxis=dict(automargin=True),
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
    )

    return fig


df = load_data()
feature_importance = load_feature_importance()


st.title("Luxury Client Experience Predictive Analytics & AI Roadmap")
st.caption(
    "A simulated luxury retail data science project for client segmentation, "
    "repeat-purchase prediction, and next-best-action recommendations."
)


# Sidebar filters
st.sidebar.header("Filters")

division_filter = st.sidebar.multiselect(
    "Primary Division",
    sorted(df["primary_division"].unique()),
    default=sorted(df["primary_division"].unique()),
)

segment_filter = st.sidebar.multiselect(
    "Client Segment",
    sorted(df["client_segment"].unique()),
    default=sorted(df["client_segment"].unique()),
)

priority_filter = st.sidebar.multiselect(
    "Business Priority",
    sorted(df["business_priority"].unique()),
    default=sorted(df["business_priority"].unique()),
)

filtered_df = df[
    df["primary_division"].isin(division_filter)
    & df["client_segment"].isin(segment_filter)
    & df["business_priority"].isin(priority_filter)
].copy()


tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Executive Summary",
        "Client Segmentation",
        "Predictive Model",
        "Next Best Action",
        "AI Roadmap",
    ]
)


with tab1:
    st.subheader("Executive Summary")

    if filtered_df.empty:
        st.warning("No data available for the selected filters.")
        st.stop()

    total_clients = len(filtered_df)
    repeat_purchase_rate = filtered_df["repeat_purchase_90d"].mean()
    avg_predicted_probability = filtered_df[
        "predicted_repeat_purchase_probability"
    ].mean()
    top_priority_clients = (
        filtered_df["model_priority_group"].eq("Top Priority").sum()
    )
    immediate_action_clients = (
        filtered_df["business_priority"].eq("Immediate").sum()
    )
    avg_spend = filtered_df["total_spend_12m"].mean()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Clients", f"{total_clients:,.0f}")
    col2.metric("Actual Repeat Purchase Rate", f"{repeat_purchase_rate:.1%}")
    col3.metric("Avg Predicted Repeat Probability", f"{avg_predicted_probability:.1%}")

    col4, col5, col6 = st.columns(3)
    col4.metric("Top Priority Clients", f"{top_priority_clients:,.0f}")
    col5.metric("Immediate Action Clients", f"{immediate_action_clients:,.0f}")
    col6.metric("Avg 12M Spend", f"${avg_spend:,.0f}")

    st.markdown("### Business Interpretation")
    st.write(
        "This dashboard identifies clients most likely to repeat purchase in the next "
        "90 days, segments them into business-friendly groups, and recommends "
        "clienteling or digital actions based on predictive model output and client behavior."
    )

    st.markdown("### Priority Group Distribution")

    priority_counts = (
        filtered_df["model_priority_group"]
        .value_counts()
        .rename_axis("Priority Group")
        .reset_index(name="Client Count")
    )

    priority_order = ["Top Priority", "High Priority", "Medium Priority", "Low Priority"]
    priority_counts["Priority Group"] = pd.Categorical(
        priority_counts["Priority Group"],
        categories=priority_order,
        ordered=True,
    )
    priority_counts = priority_counts.sort_values("Priority Group", ascending=False)

    fig_priority = horizontal_bar(
        priority_counts,
        x_col="Client Count",
        y_col="Priority Group",
        x_title="Client Count",
        y_title="Priority Group",
        height=350,
    )

    st.plotly_chart(fig_priority, use_container_width=True)


with tab2:
    st.subheader("Client Segmentation")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Segment Distribution")

        segment_counts = (
            filtered_df["client_segment"]
            .value_counts()
            .rename_axis("Client Segment")
            .reset_index(name="Client Count")
            .sort_values("Client Count", ascending=True)
        )

        fig_segment = horizontal_bar(
            segment_counts,
            x_col="Client Count",
            y_col="Client Segment",
            x_title="Client Count",
            y_title="Client Segment",
            height=500,
        )

        st.plotly_chart(fig_segment, use_container_width=True)

    with col2:
        st.markdown("### Average Spend by Segment")

        spend_by_segment = (
            filtered_df.groupby("client_segment")["total_spend_12m"]
            .mean()
            .sort_values(ascending=True)
            .reset_index()
            .rename(
                columns={
                    "client_segment": "Client Segment",
                    "total_spend_12m": "Average 12M Spend",
                }
            )
        )

        fig_spend = px.bar(
            spend_by_segment,
            x="Average 12M Spend",
            y="Client Segment",
            orientation="h",
            text="Average 12M Spend",
        )

        fig_spend.update_traces(
            texttemplate="$%{text:,.0f}",
            textposition="outside",
            cliponaxis=False,
        )

        fig_spend.update_layout(
            xaxis_title="Average 12M Spend",
            yaxis_title="Client Segment",
            height=500,
            margin=dict(l=20, r=60, t=20, b=20),
            yaxis=dict(automargin=True),
        )

        st.plotly_chart(fig_spend, use_container_width=True)

    st.markdown("### Segment Performance Summary")

    segment_summary = (
        filtered_df.groupby("client_segment")
        .agg(
            clients=("client_id", "count"),
            avg_spend=("total_spend_12m", "mean"),
            avg_engagement=("engagement_score", "mean"),
            avg_predicted_repeat_probability=(
                "predicted_repeat_purchase_probability",
                "mean",
            ),
            repeat_purchase_rate=("repeat_purchase_90d", "mean"),
        )
        .reset_index()
        .sort_values("avg_predicted_repeat_probability", ascending=False)
    )

    st.dataframe(
        segment_summary.style.format(
            {
                "avg_spend": "${:,.0f}",
                "avg_engagement": "{:.1f}",
                "avg_predicted_repeat_probability": "{:.1%}",
                "repeat_purchase_rate": "{:.1%}",
            }
        ),
        use_container_width=True,
    )


with tab3:
    st.subheader("Predictive Model")

    st.markdown("### Model Results")

    col1, col2, col3 = st.columns(3)
    col1.metric("Best Model", "Logistic Regression")
    col2.metric("AUC", "0.830")
    col3.metric("Accuracy", "0.747")

    st.write(
        "The model predicts whether a client is likely to repeat purchase within "
        "the next 90 days. The strongest drivers are purchase history, engagement, "
        "recency, spend, frequency, and clienteling touchpoints."
    )

    st.markdown("### Top Feature Drivers")

    if not feature_importance.empty:
        top_features = feature_importance.head(15).copy()
        top_features = top_features.sort_values("importance", ascending=True)

        fig_features = px.bar(
            top_features,
            x="importance",
            y="feature",
            orientation="h",
            text="importance",
        )

        fig_features.update_traces(
            texttemplate="%{text:.3f}",
            textposition="outside",
            cliponaxis=False,
        )

        fig_features.update_layout(
            xaxis_title="Importance",
            yaxis_title="Feature",
            height=550,
            margin=dict(l=20, r=60, t=20, b=20),
            yaxis=dict(automargin=True),
        )

        st.plotly_chart(fig_features, use_container_width=True)

        st.dataframe(
            feature_importance.head(15).style.format({"importance": "{:.4f}"}),
            use_container_width=True,
        )
    else:
        st.info("Feature importance file not found.")

    st.markdown("### Model Priority by Predicted Probability")

    probability_summary = (
        filtered_df.groupby("model_priority_group")[
            "predicted_repeat_purchase_probability"
        ]
        .mean()
        .reset_index()
        .rename(
            columns={
                "model_priority_group": "Priority Group",
                "predicted_repeat_purchase_probability": "Average Predicted Probability",
            }
        )
    )

    priority_order = ["Top Priority", "High Priority", "Medium Priority", "Low Priority"]
    probability_summary["Priority Group"] = pd.Categorical(
        probability_summary["Priority Group"],
        categories=priority_order,
        ordered=True,
    )
    probability_summary = probability_summary.sort_values(
        "Priority Group", ascending=False
    )

    fig_probability = px.bar(
        probability_summary,
        x="Average Predicted Probability",
        y="Priority Group",
        orientation="h",
        text="Average Predicted Probability",
    )

    fig_probability.update_traces(
        texttemplate="%{text:.1%}",
        textposition="outside",
        cliponaxis=False,
    )

    fig_probability.update_layout(
        xaxis_title="Average Predicted Repeat-Purchase Probability",
        yaxis_title="Priority Group",
        height=350,
        margin=dict(l=20, r=60, t=20, b=20),
        yaxis=dict(automargin=True),
    )

    st.plotly_chart(fig_probability, use_container_width=True)


with tab4:
    st.subheader("Next Best Action")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Action Distribution")

        action_counts = (
            filtered_df["next_best_action"]
            .value_counts()
            .rename_axis("Next Best Action")
            .reset_index(name="Client Count")
            .sort_values("Client Count", ascending=True)
        )

        fig_action = horizontal_bar(
            action_counts,
            x_col="Client Count",
            y_col="Next Best Action",
            x_title="Client Count",
            y_title="Next Best Action",
            height=550,
        )

        st.plotly_chart(fig_action, use_container_width=True)

    with col2:
        st.markdown("### Business Priority Distribution")

        business_priority_counts = (
            filtered_df["business_priority"]
            .value_counts()
            .rename_axis("Business Priority")
            .reset_index(name="Client Count")
        )

        priority_order = ["Immediate", "This Week", "This Month", "Monitor"]
        business_priority_counts["Business Priority"] = pd.Categorical(
            business_priority_counts["Business Priority"],
            categories=priority_order,
            ordered=True,
        )
        business_priority_counts = business_priority_counts.sort_values(
            "Business Priority", ascending=False
        )

        fig_business_priority = horizontal_bar(
            business_priority_counts,
            x_col="Client Count",
            y_col="Business Priority",
            x_title="Client Count",
            y_title="Business Priority",
            height=350,
        )

        st.plotly_chart(fig_business_priority, use_container_width=True)

    st.markdown("### Average Predicted Probability by Action")

    action_probability = (
        filtered_df.groupby("next_best_action")["predicted_repeat_purchase_probability"]
        .mean()
        .sort_values(ascending=True)
        .reset_index()
        .rename(
            columns={
                "next_best_action": "Next Best Action",
                "predicted_repeat_purchase_probability": "Average Predicted Probability",
            }
        )
    )

    fig_action_probability = px.bar(
        action_probability,
        x="Average Predicted Probability",
        y="Next Best Action",
        orientation="h",
        text="Average Predicted Probability",
    )

    fig_action_probability.update_traces(
        texttemplate="%{text:.1%}",
        textposition="outside",
        cliponaxis=False,
    )

    fig_action_probability.update_layout(
        xaxis_title="Average Predicted Repeat-Purchase Probability",
        yaxis_title="Next Best Action",
        height=550,
        margin=dict(l=20, r=60, t=20, b=20),
        yaxis=dict(automargin=True),
    )

    st.plotly_chart(fig_action_probability, use_container_width=True)

    st.markdown("### Client-Level Action Table")

    table_columns = [
        "client_id",
        "primary_division",
        "client_tier",
        "client_segment",
        "model_priority_group",
        "predicted_repeat_purchase_probability",
        "next_best_action",
        "recommended_outreach_channel",
        "business_priority",
        "action_rationale",
    ]

    table_df = filtered_df[table_columns].copy()

    priority_rank = {
        "Immediate": 1,
        "This Week": 2,
        "This Month": 3,
        "Monitor": 4,
    }

    table_df["priority_rank"] = table_df["business_priority"].map(priority_rank)
    table_df = table_df.sort_values(
        ["priority_rank", "predicted_repeat_purchase_probability"],
        ascending=[True, False],
    ).drop(columns="priority_rank")

    st.dataframe(
        table_df.style.format({"predicted_repeat_purchase_probability": "{:.1%}"}),
        use_container_width=True,
        height=500,
    )


with tab5:
    st.subheader("AI Roadmap")

    st.markdown(
        """
        ### Phase 1: Predictive Client Prioritization
        Build a repeat-purchase prediction model that helps identify clients most likely
        to re-engage within the next 90 days.

        ### Phase 2: Next-Best-Action Testing
        Convert model outputs into clienteling and digital outreach recommendations.
        Test impact through campaign tracking, advisor feedback, and A/B testing where appropriate.

        ### Phase 3: Brand-Safe GenAI Clienteling Assistant
        Pilot a GenAI-assisted message drafting workflow for client advisors.
        The assistant should suggest outreach language based on client segment, prior engagement,
        division interest, and recommended action.

        Human review should remain required to protect brand voice, client trust, and service quality.

        ### Phase 4: MLOps, Monitoring, and Governance
        Establish model monitoring, refresh cadence, version control, business owner review,
        bias checks, and adoption governance before scaling across teams.
        """
    )

    st.markdown("### Example GenAI Pilot Concept")
    st.info(
        "A client advisor selects a client segment and recommended action. "
        "The assistant drafts a brand-appropriate outreach message, explains the rationale, "
        "and requires human approval before any client communication."
    )

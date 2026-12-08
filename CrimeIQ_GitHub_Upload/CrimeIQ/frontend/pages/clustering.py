import streamlit as st
import requests
import pandas as pd
import plotly.express as px

API_BASE_URL = "http://localhost:8000"

st.title("City Risk Clustering")

if st.button("Run Clustering"):

    response = requests.post(
        f"{API_BASE_URL}/clustering/cities"
    )
    if response.status_code != 200:
        st.error(
            f"Backend error {response.status_code}.\n\n"
            f"{response.text[:500]}"
        )
        st.stop()

    data = response.json()

    clusters = data.get(
        "clusters",
        []
    )

    if clusters:

        df = pd.DataFrame(clusters)

        st.dataframe(df)

        # ── colour map matching your 4 tiers ─────────────────────────
        tier_colours = {
            "LOW":      "#4F8BF9",
            "MEDIUM":   "#F5A623",
            "HIGH":     "#E8524A",
            "CRITICAL": "#B91C1C",
        }

        fig = px.scatter(
            df,
            x="city",
            y="risk_score",
            color="risk_tier",
            text="city",
            color_discrete_map=tier_colours,
            title="City Risk Clusters — Risk Score by City",
            labels={
                "city": "City",
                "risk_score": "Risk Score",
                "risk_tier": "Risk Tier"
            },
            height=550,
        )

        fig.update_traces(
            textposition="top center",
            textfont=dict(size=10),
            marker=dict(size=12),
        )

        fig.update_layout(
            xaxis_tickangle=-40,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            legend_title_text="Risk Tier",
            margin=dict(l=40, r=20, t=60, b=120),
            yaxis=dict(title="Risk Score"),
        )

        st.plotly_chart(fig, use_container_width=True)

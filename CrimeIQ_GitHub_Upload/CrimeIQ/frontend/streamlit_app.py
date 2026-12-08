import streamlit as st
import requests

API_BASE_URL = "http://localhost:8000"

st.set_page_config(
    page_title="CrimeIQ",
    layout="wide"
)

st.title("CrimeIQ")
st.subheader(
    "Agentic Crime Intelligence System"
)

query = st.text_area(
    "Enter your query"
)

if st.button("Run Analysis"):

    if not query:

        st.warning("Please enter a query.")

    else:

        with st.spinner("Processing..."):

            try:
                response = requests.post(
                    f"{API_BASE_URL}/query/",
                    json={
                        "query": query
                    }
                )

                if response.status_code != 200:
                    st.error(
                        f"Backend error {response.status_code}. "
                        f"Check the uvicorn terminal for details.\n\n"
                        f"{response.text[:500]}"
                    )
                    st.stop()

                data = response.json()

                st.markdown("## Response")

                # ── smart response renderer ──────────────────────────────────
                resp = data.get("response")

                if isinstance(resp, dict) and resp.get("type") == "clustering":
                    clusters = resp.get("clusters", [])
                    if clusters:
                        import pandas as pd
                        import plotly.express as px

                        df_cl = pd.DataFrame(clusters)

                        tier_colours = {
                            "LOW":      "#4F8BF9",
                            "MEDIUM":   "#F5A623",
                            "HIGH":     "#E8524A",
                            "CRITICAL": "#B91C1C",
                        }

                        fig = px.scatter(
                            df_cl,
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
                        )

                        st.plotly_chart(fig, use_container_width=True)

                elif isinstance(resp, dict) and "forecast_data" in resp:
                    forecast_rows = resp["forecast_data"]
                    summary = resp.get("summary", "")

                    if forecast_rows:
                        import pandas as pd
                        import plotly.graph_objects as go

                        df_fc = pd.DataFrame(forecast_rows)

                        fig = go.Figure()

                        fig.add_trace(go.Scatter(
                            x=pd.concat([df_fc["year"], df_fc["year"].iloc[::-1]]),
                            y=pd.concat([df_fc["upper_bound"], df_fc["lower_bound"].iloc[::-1]]),
                            fill="toself",
                            fillcolor="rgba(99, 110, 250, 0.15)",
                            line=dict(color="rgba(255,255,255,0)"),
                            hoverinfo="skip",
                            name="95% Confidence Interval"
                        ))

                        fig.add_trace(go.Scatter(
                            x=df_fc["year"],
                            y=df_fc["prediction"],
                            mode="lines+markers",
                            line=dict(color="rgb(99, 110, 250)", width=2.5),
                            marker=dict(size=7),
                            hovertemplate="Year: %{x}<br>Predicted: %{y:,.0f} cases<extra></extra>",
                            name="Predicted Cases"
                        ))

                        fig.update_layout(
                            title="Crime Forecast",
                            xaxis=dict(title="Year", tickmode="linear", dtick=1),
                            yaxis=dict(title="Predicted Number of Cases", rangemode="tozero"),
                            hovermode="x unified",
                            template="plotly_white"
                        )

                        st.plotly_chart(fig, use_container_width=True)

                    if summary:
                        st.markdown(summary)


                if isinstance(resp, dict) and "trend_data" in resp:
                    # ── Trend response: chart + summary ──────────────────────
                    trend_rows = resp["trend_data"]
                    summary    = resp.get("summary", "")

                    if trend_rows:
                        import pandas as pd
                        import plotly.graph_objects as go

                        df_trend = pd.DataFrame(trend_rows)          # columns: year, count

                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=df_trend["year"],
                            y=df_trend["count"],
                            mode="lines+markers",
                            line=dict(color="#4F8BF9", width=2.5),
                            marker=dict(size=7),
                            name="Cases",
                            hovertemplate="Year: %{x}<br>Cases: %{y}<extra></extra>"
                        ))
                        fig.update_layout(
                            title="Crime Trend Over Years",
                            xaxis_title="Year",
                            yaxis_title="Number of Cases",
                            xaxis=dict(tickmode="linear", dtick=1),
                            plot_bgcolor="rgba(0,0,0,0)",
                            paper_bgcolor="rgba(0,0,0,0)",
                            hovermode="x unified",
                            margin=dict(l=40, r=20, t=50, b=40),
                        )
                        st.plotly_chart(fig, use_container_width=True)

                    if summary:
                        st.markdown(summary)

                elif isinstance(resp, dict) and "summary" in resp:
                    # ── Other dict responses: just show summary ───────────────
                    st.markdown(resp.get("summary", ""))

                elif isinstance(resp, dict) and "high_growth_cities" in resp:
                    # ── Risk/Growth response: formatted table ─────────────────
                    crime_type = resp.get("crime_type", "Crime")
                    cities = resp.get("high_growth_cities", [])
                    
                    st.markdown(f"### Fastest Growing Cities for {crime_type}")
                    
                    if cities:
                        import pandas as pd
                        df_risk = pd.DataFrame(cities)
                        
                        # Rename and format columns
                        df_risk = df_risk.rename(columns={
                            "city": "City",
                            "growth_rate": "Growth Rate",
                            "start_count": "Start Count",
                            "latest_count": "Latest Count"
                        })
                        
                        # Format the growth rate percentage
                        df_risk["Growth Rate"] = df_risk["Growth Rate"].apply(lambda x: f"+{x:,.2f}%")
                        
                        st.dataframe(df_risk, use_container_width=True, hide_index=True)
                    else:
                        st.info("No growth data found.")

                elif isinstance(resp, str):
                    # ── Plain text / markdown ─────────────────────────────────
                    st.markdown(resp)

                else:
                    # ── Fallback ──────────────────────────────────────────────
                    st.write(resp)
                # ── end renderer ─────────────────────────────────────────────

                st.markdown("---")

                st.markdown(
                    f"**Detected Intent:** "
                    f"{data.get('intent')}"
                )

            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to the backend. "
                    "Make sure uvicorn is running on port 8000."
                )

if st.button("Generate Intelligence Report"):

    if not query:

        st.warning("Please enter a query.")

    else:

        with st.spinner(
            "Generating report..."
        ):

            try:
                response = requests.post(
                    f"{API_BASE_URL}/reports/generate",
                    json={
                        "query": query
                    }
                )

                if response.status_code != 200:
                    st.error(
                        f"Backend error {response.status_code}. "
                        f"Check the uvicorn terminal for details.\n\n"
                        f"{response.text[:500]}"
                    )
                    st.stop()

                data = response.json()

                report = data.get("report")

                if report:

                    st.success(
                        "Report generated successfully"
                    )

                    st.write(
                        report["file_path"]
                    )

            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to the backend. "
                    "Make sure uvicorn is running on port 8000."
                )

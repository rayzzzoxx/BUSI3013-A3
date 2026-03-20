import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Revenue Concentration & Pareto Analyzer", layout="wide")
st.title("📊 Revenue Concentration & Pareto Analyzer")
st.write("Upload any retail order dataset to identify which product categories drive the most revenue — and which ones are quietly underperforming.")

# --- REQUIRED COLUMNS ---
REQUIRED_COLUMNS = ['category', 'total_revenue']

# --- FILE UPLOAD ---
uploaded_file = st.file_uploader("Upload your dataset (CSV)", type="csv")

if uploaded_file is not None:

    # STUDENT NOTE: Load the uploaded CSV into a DataFrame
    df = pd.read_csv(uploaded_file)

    # STUDENT NOTE: Validate that required columns are present before any computation
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        st.error(f"Missing required columns: {missing}. Please check your file.")
        st.stop()

    # STUDENT NOTE: Display first 10 rows so the user can verify their data loaded correctly
    st.subheader("Data Preview")
    st.dataframe(df.head(10))

    # --- INTERACTIVE FILTER ---
    # STUDENT NOTE: Let user choose how many top categories to include in the analysis
    # This directly changes all computed values and charts below
    max_cats = len(df)
    top_n = st.slider(
        "Number of top categories to analyze",
        min_value=5,
        max_value=max_cats,
        value=min(20, max_cats),
        step=1
    )

    # STUDENT NOTE: Filter DataFrame to only include the top N categories by revenue
    df_filtered = df.sort_values('total_revenue', ascending=False).head(top_n).copy()

    # --- METRIC COMPUTATION ---
    # STUDENT NOTE: Compute total revenue across selected categories
    total_revenue = df_filtered['total_revenue'].sum()

    # STUDENT NOTE: Compute cumulative revenue in descending order
    df_filtered['cumulative_revenue'] = df_filtered['total_revenue'].cumsum()

    # STUDENT NOTE: Compute cumulative % of revenue
    df_filtered['cumulative_pct'] = (df_filtered['cumulative_revenue'] / total_revenue * 100).round(2)

    # STUDENT NOTE: Compute individual revenue % per category
    df_filtered['revenue_pct'] = (df_filtered['total_revenue'] / total_revenue * 100).round(2)

    # STUDENT NOTE: Compute category % for Lorenz curve x-axis
    n = len(df_filtered)
    df_filtered['category_pct'] = ((df_filtered.reset_index().index + 1) / n * 100).round(2)

    # STUDENT NOTE: Compute Gini coefficient using standard formula
    revenues = df_filtered['total_revenue'].sort_values(ascending=True).values
    index = np.arange(1, n + 1)
    gini = (2 * np.sum(index * revenues) / (n * np.sum(revenues))) - (n + 1) / n

    # STUDENT NOTE: Find how many categories account for 80% of revenue
    pareto_cutoff = df_filtered[df_filtered['cumulative_pct'] <= 80]
    n_top = len(pareto_cutoff)
    pct_categories = round((n_top / n * 100), 1)

    # STUDENT NOTE: Flag each category as Top 80% or Long Tail
    df_filtered['pareto_group'] = df_filtered['cumulative_pct'].apply(
        lambda x: 'Top 80%' if x <= 80 else 'Long Tail'
    )

    # --- HEADLINE METRICS ---
    st.subheader("Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Gini Coefficient", f"{gini:.4f}")
    col2.metric("Total Revenue", f"R${total_revenue:,.0f}")
    col3.metric("Categories Driving 80% Revenue", f"{n_top} / {n}")
    col4.metric("% of Categories in Top 80%", f"{pct_categories}%")

    # --- CHART 1: LORENZ CURVE ---
    st.subheader("Lorenz Curve — Revenue Concentration")
    lorenz_x = np.concatenate([[0], df_filtered['category_pct'].values])
    lorenz_y = np.concatenate([[0], df_filtered['cumulative_pct'].values])

    fig_lorenz = go.Figure()
    fig_lorenz.add_trace(go.Scatter(
        x=[0, 100], y=[0, 100],
        mode='lines', name='Perfect Equality',
        line=dict(color='gray', dash='dash')
    ))
    fig_lorenz.add_trace(go.Scatter(
        x=lorenz_x, y=lorenz_y,
        mode='lines', name='Actual Revenue Distribution',
        line=dict(color='#636EFA', width=3),
        fill='tonexty', fillcolor='rgba(99, 110, 250, 0.1)'
    ))
    fig_lorenz.update_layout(
        title=f'Lorenz Curve (Gini = {gini:.4f})',
        xaxis_title='Cumulative % of Product Categories',
        yaxis_title='Cumulative % of Revenue'
    )
    st.plotly_chart(fig_lorenz, use_container_width=True)

    # --- CHART 2: PARETO BAR CHART ---
    st.subheader("Pareto Chart — Revenue by Category")
    fig_pareto = go.Figure()
    fig_pareto.add_trace(go.Bar(
        x=df_filtered['category'],
        y=df_filtered['total_revenue'],
        name='Total Revenue (R$)',
        marker_color='#636EFA',
        yaxis='y1'
    ))
    fig_pareto.add_trace(go.Scatter(
        x=df_filtered['category'],
        y=df_filtered['cumulative_pct'],
        name='Cumulative % of Revenue',
        mode='lines+markers',
        line=dict(color='red', width=2),
        yaxis='y2'
    ))
    fig_pareto.add_hline(
        y=80, line_dash='dash', line_color='orange',
        annotation_text='80% Threshold', yref='y2'
    )
    fig_pareto.update_layout(
        title='Pareto Chart — Revenue by Product Category',
        xaxis=dict(tickangle=-45),
        yaxis=dict(title='Total Revenue (R$)'),
        yaxis2=dict(title='Cumulative %', overlaying='y', side='right', range=[0, 110])
    )
    st.plotly_chart(fig_pareto, use_container_width=True)

    # --- CHART 3: SUMMARY TABLE ---
    st.subheader("Revenue Summary Table")
    summary = df_filtered[['category', 'total_revenue', 'revenue_pct', 'cumulative_pct', 'pareto_group']].copy()
    summary.columns = ['Category', 'Total Revenue (R$)', 'Revenue %', 'Cumulative %', 'Pareto Group']
    st.dataframe(summary, use_container_width=True)

    # --- INTERPRETATION ---
    st.info(f"""
    **What this metric shows:** The Pareto analysis measures how evenly revenue is distributed across product categories.
    A Gini coefficient of {gini:.2f} indicates high revenue concentration — a small number of categories are responsible for the majority of sales.

    **Current result:** Only {n_top} out of {n} categories ({pct_categories}% of the total) generate 80% of all revenue.
    The remaining categories form a long tail with minimal individual impact.

    **What to watch:** Categories in the Top 80% group deserve priority investment in inventory, marketing, and supplier relationships.
    Long Tail categories should be reviewed — some may be worth growing, others may be candidates for discontinuation.
    """)


import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Segmentation Dashboard")
st.write("Group customers based on income and purchasing behaviour.")

st.sidebar.header("Dashboard Settings")

clusters = st.sidebar.slider(
    "Number of customer groups",
    min_value=2,
    max_value=6,
    value=3
)

st.subheader("1. Customer Data")

uploaded_file = st.file_uploader(
    "Upload your customer CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    st.info("Using sample customer data.")
    np.random.seed(42)
    df = pd.DataFrame({
        "CustomerID": range(1, 101),
        "Annual Income (k$)": np.random.randint(15, 140, 100),
        "Spending Score (1-100)": np.random.randint(1, 100, 100)
    })

st.dataframe(df, use_container_width=True)

income = "Annual Income (k$)"
spending = "Spending Score (1-100)"

if income in df.columns and spending in df.columns:
    if len(df) >= clusters and df[[income, spending]].notna().all().all():

        st.subheader("2. Customer Grouping")

        X = df[[income, spending]]

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = KMeans(
            n_clusters=clusters,
            random_state=42,
            n_init=10
        )

        df["Customer Group"] = model.fit_predict(X_scaled)

        st.success("Customer segmentation completed!")

        st.subheader("3. Customer Analysis")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Customers", len(df))
        col2.metric("Customer Groups", clusters)
        col3.metric("Average Income", f"{df[income].mean():.1f} k$")

        st.subheader("4. Customer Segmentation Graph")

        fig, ax = plt.subplots(figsize=(9, 5))

        scatter = ax.scatter(
            df[income],
            df[spending],
            c=df["Customer Group"],
            cmap="viridis",
            s=60
        )

        ax.set_xlabel("Annual Income (k$)")
        ax.set_ylabel("Spending Score")
        ax.set_title("Customer Groups Using K-Means")
        fig.colorbar(scatter, ax=ax, label="Customer Group")

        st.pyplot(fig)

        st.subheader("5. Group Summary")

        summary = df.groupby("Customer Group").agg(
            Customer_Count=("CustomerID", "count"),
            Average_Income=(income, "mean"),
            Average_Spending=(spending, "mean")
        )

        st.dataframe(summary, use_container_width=True)

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Segmentation Results",
            data=csv,
            file_name="customer_segments.csv",
            mime="text/csv"
        )

    else:
        st.error("Please provide enough valid customer records.")
else:
    st.error(
        "CSV must contain Annual Income (k$) "
        "and Spending Score (1-100) columns."
    )

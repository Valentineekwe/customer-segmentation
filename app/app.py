
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Customer Segmentation",
    layout="wide"
)

st.title("Customer Segmentation Dashboard")

st.write(
    "Analyze customer behaviour using RFM "
    "and K-Means clustering."
)

# Load saved files
scaler = joblib.load("models/rfm_scaler.pkl")
model = joblib.load("models/kmeans_model.pkl")

uploaded_file = st.file_uploader(
    "Upload customer RFM CSV",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    required = [
        "CustomerID",
        "Recency",
        "Frequency",
        "Monetary"
    ]

    if not all(col in data.columns for col in required):
        st.error("The uploaded file is missing required columns.")

    else:

        features = data[
            ["Recency", "Frequency", "Monetary"]
        ].copy()

        if (features < 0).any().any():
            st.error("RFM values cannot be negative.")

        else:

            transformed = np.log1p(features)

            scaled = scaler.transform(transformed)

            data["Cluster"] = model.predict(scaled)

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Customers",
                len(data)
            )

            col2.metric(
                "Customer Segments",
                data["Cluster"].nunique()
            )

            col3.metric(
                "Average Spending",
                round(data["Monetary"].mean(), 2)
            )

            st.subheader("Customer Segments")

            st.bar_chart(
                data["Cluster"].value_counts().sort_index()
            )

            st.subheader("Customer Data")

            st.dataframe(data)

            st.download_button(
                "Download Segmented Customers",
                data.to_csv(index=False),
                "customer_segments.csv",
                "text/csv"
            )

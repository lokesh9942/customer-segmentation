import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

APP_DIR = Path(__file__).resolve().parent
SAMPLE_PATH = APP_DIR / "data" / "sample_customers.csv"

st.set_page_config(page_title="Customer Segmentation Studio", page_icon="🧭", layout="wide")
st.title("🧭 Customer Segmentation Studio")
st.caption("Explore customer behavior, discover groups, and export segment assignments.")


def read_uploaded_csv(uploaded_file):
    try:
        return pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read that CSV: {exc}")
        st.stop()


with st.sidebar:
    st.header("Dataset")
    uploaded = st.file_uploader("Upload a customer CSV", type=["csv"])
    if uploaded is None:
        data = pd.read_csv(SAMPLE_PATH)
        st.caption("Showing fictional sample data.")
    else:
        data = read_uploaded_csv(uploaded)

    numeric_columns = data.select_dtypes(include=np.number).columns.tolist()
    id_candidates = [c for c in data.columns if c.casefold() in {"customerid", "customer_id", "id"}]
    default_features = [c for c in numeric_columns if c not in id_candidates]
    features = st.multiselect("Numeric features", numeric_columns, default=default_features)
    cluster_count = st.slider("Number of segments", min_value=2, max_value=10, value=4)
    run = st.button("Build segments", type="primary", use_container_width=True)

st.subheader("Dataset preview")
if data.empty:
    st.error("The uploaded CSV has no rows.")
    st.stop()
st.write(f"**{len(data):,} customers** · **{len(data.columns)} columns**")
st.dataframe(data.head(12), use_container_width=True, hide_index=True)

if run or "segmented_data" not in st.session_state or st.session_state.get("input_name") != (uploaded.name if uploaded else "sample"):
    if len(features) < 2:
        st.warning("Select at least two numeric features in the sidebar.")
        st.stop()
    if len(data) < cluster_count:
        st.error(f"You need at least {cluster_count} customer rows for this many segments.")
        st.stop()
    numeric = data[features].replace([np.inf, -np.inf], np.nan)
    if numeric.isna().all(axis=None):
        st.error("Selected features contain no usable numeric values.")
        st.stop()
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=cluster_count, n_init=10, random_state=42)),
    ])
    try:
        labels = pipeline.fit_predict(numeric)
    except ValueError as exc:
        st.error(f"Unable to cluster this data: {exc}")
        st.stop()
    result = data.copy()
    result["Segment"] = labels + 1
    st.session_state["segmented_data"] = result
    st.session_state["features"] = features
    st.session_state["cluster_count"] = cluster_count
    st.session_state["input_name"] = uploaded.name if uploaded else "sample"
    st.session_state["scaled_features"] = pipeline.named_steps["scaler"].transform(
        pipeline.named_steps["imputer"].transform(numeric)
    )

result = st.session_state["segmented_data"]
features = st.session_state["features"]
labels = result["Segment"]

st.subheader("Segment overview")
counts = labels.value_counts().sort_index()
cols = st.columns(min(len(counts), 5))
for col, (segment, count) in zip(cols, counts.items()):
    col.metric(f"Segment {segment}", f"{count:,} customers", f"{count / len(result):.1%}")

left, right = st.columns(2)
with left:
    st.markdown("#### Segment sizes")
    size_frame = counts.rename_axis("Segment").reset_index(name="Customers")
    st.plotly_chart(px.bar(size_frame, x="Segment", y="Customers", color="Segment", title="Customers per segment"), use_container_width=True)
with right:
    st.markdown("#### Feature profiles")
    profile = result.groupby("Segment")[features].mean().round(2)
    st.dataframe(profile, use_container_width=True)

st.markdown("#### Customer map (PCA projection)")
scaled = st.session_state["scaled_features"]
coords = PCA(n_components=2, random_state=42).fit_transform(scaled)
plot_data = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1], "Segment": labels.astype(str)})
if "CustomerID" in result.columns:
    plot_data["CustomerID"] = result["CustomerID"].astype(str)
st.plotly_chart(px.scatter(plot_data, x="PC1", y="PC2", color="Segment", hover_data=["CustomerID"] if "CustomerID" in plot_data else None, title="Customers projected into two dimensions"), use_container_width=True)

st.subheader("Customer assignments")
st.dataframe(result, use_container_width=True, hide_index=True)
buffer = io.BytesIO()
result.to_csv(buffer, index=False)
st.download_button("Download assignments as CSV", data=buffer.getvalue(), file_name="customer_segments.csv", mime="text/csv")

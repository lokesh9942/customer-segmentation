# Customer Segmentation Studio

An interactive Streamlit app for exploring customer demographics and purchasing behavior, building K-means segments, and exporting segment assignments. Includes a synthetic sample dataset so the app works immediately.

## Run locally

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. Upload a CSV with numeric customer features, or use `data/sample_customers.csv`. Select features in the sidebar. IDs and categorical columns are retained for display/export but not used by K-means. Missing numeric values are imputed and features are standardized before clustering.

## Data format

CSV should contain one row per customer and at least two numeric features. An optional `CustomerID` column is treated as an identifier. The included synthetic data is fictional and intended for demonstration only.

## Deploy

### Streamlit Community Cloud
1. Push this folder's contents to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository and set the main file to `app.py`.
3. Deploy. Dependencies are declared in `requirements.txt`.

### Docker

```bash
docker build -t customer-segmentation .
docker run --rm -p 8501:8501 customer-segmentation
```

Visit `http://localhost:8501`.

## What it includes
- Choose feature columns and number of clusters (2–10).
- K-means clustering with imputation and scaling.
- Segment counts, feature profiles, PCA view, and cluster-size chart.
- Downloadable CSV with assigned segment labels.
- Docker configuration and Streamlit health check.

## Notes
K-means finds groups based on the selected numeric features; it does not establish cause or business value. Review the segment profiles and validate them with domain context before making customer decisions. The PCA chart is a two-dimensional projection for visualization and may hide some differences.

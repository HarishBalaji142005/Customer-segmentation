# Customer Segmentation Dashboard — Streamlit deployment

This deployment bundle replaces the old dashboard's machine-specific Windows CSV path and removes the dependency on a separately running localhost Flask server.

## Files

- `dashboard.py` — Streamlit dashboard, filters, charts, data export, and new-customer prediction.
- `segmented_customers.csv` — supplied customer dataset with existing cluster labels.
- `train_model.py` — trains and evaluates a Random Forest to predict the existing `Cluster` labels.
- `customer_cluster_model.pkl` — trained model bundle used by the dashboard.
- `requirements.txt` — pinned Python dependencies for Streamlit Community Cloud.

## Run locally (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
streamlit run dashboard.py
```

The supplied model file is already included. Run `python train_model.py` again only if you replace or update `segmented_customers.csv`.

## Deploy to Streamlit Community Cloud

1. Upload these files to the root of the GitHub repository.
2. Replace the repository's existing `dashboard.py` with this `dashboard.py`.
3. Keep `segmented_customers.csv` in the repository root.
4. Add `requirements.txt`, `train_model.py`, and `customer_cluster_model.pkl` to the root.
5. Go to <https://share.streamlit.io/> and sign in with GitHub.
6. Create an app using repository `HarishBalaji142005/Customer-segmentation`, branch `main`, and main file path `dashboard.py`.
7. In Advanced settings, select Python 3.11, then deploy.

## Important data interpretation note

The supplied `segmented_customers.csv` has 5,000 rows, 10 cluster labels (0–9), standardized continuous feature columns, and integer-encoded categorical columns. The original unscaled source data and category-name mappings were not included in the supplied project archive. Therefore, the dashboard labels the fields as standardized values / encoded codes and uses those same representations for prediction. Do not interpret the category codes as names or the standardized continuous values as rupee amounts.

The notebook contains earlier experiments with four K-Means clusters, but the supplied final CSV contains ten existing labels. This deployment trains the prediction model against the labels in the supplied final CSV so predictions match the dashboard's displayed cluster IDs. It is a supervised model learning to reproduce those existing labels, not a fresh redefinition of the clusters.

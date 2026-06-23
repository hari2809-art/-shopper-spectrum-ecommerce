# Shopper Spectrum — Build Plan (Finish Today)

✅ **Your dataset has been processed and the full pipeline validated end-to-end.** Everything below is real output from your `online_retail.csv` (541,909 rows), not a placeholder.

## Folder structure (already set up for you)

```
shopper-spectrum/
├── data/
│   └── online_retail.csv          ← your dataset (copied in)
├── Shopper_Spectrum_Analysis.ipynb ← run this in VS Code
├── streamlit_app.py                ← run this after the notebook
├── requirements.txt
├── rfm_kmeans_model.pkl            ← pre-built from your data (notebook will regenerate if you re-run)
├── rfm_scaler.pkl
├── cluster_label_map.pkl
└── item_similarity.pkl
```

Open this whole `shopper-spectrum` folder in VS Code: `File > Open Folder`.

## What already ran successfully on your data

| Step | Result |
|---|---|
| Raw rows | 541,909 |
| After cleaning (missing CustomerID, cancelled invoices, qty/price ≤ 0, dupes) | 392,692 rows |
| Unique customers | 4,338 |
| Unique products | 3,877 |
| Date range | 2022-12-01 to 2023-12-09 |
| Clustering | KMeans, k=4, **log1p + StandardScaler** on RFM (raw RFM is heavily skewed by a few huge spenders — log-transform first gives balanced, business-usable segments instead of one giant cluster) |
| Silhouette score (k=4) | 0.34 (reasonable for real-world skewed retail RFM data) |
| Segment sizes | At-Risk: 1,622 · Regular: 1,166 · Occasional: 837 · High-Value: 713 |
| Recommendation system | Item-based CF, cosine similarity, top-20 lookup per product (3,877 products) |

The `.pkl` files in the folder are already built from your real data — you can run the Streamlit app right now without touching the notebook. But **you should still run the notebook** since it's part of your graded deliverable (it needs to show your work, visualizations, and outputs).

## Step 0 — Environment (5 min)

```bash
cd shopper-spectrum
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```
In VS Code, install the **Jupyter** extension if you haven't, open the `.ipynb`, and pick the `venv` interpreter (top-right kernel picker).

## Step 1 — Run the notebook top to bottom (45–60 min)

`DATA_PATH` is already set to `data/online_retail.csv` — just run all cells (`Run All`). It will overwrite the `.pkl` files with freshly trained versions, which is what you want for the submission to be self-contained and reproducible.

| # | Section | What it does |
|---|---------|--------------|
| 1 | Dataset Collection & Understanding | loads CSV, checks shape/dtypes/missing values |
| 2 | Data Preprocessing | drops missing `CustomerID`, removes cancelled invoices, removes qty/price ≤ 0 |
| 3 | EDA | country volume, top products, monthly trend, monetary distribution |
| 4 | RFM Feature Engineering | Recency / Frequency / Monetary per customer |
| 5 | Log-transform + Standardize + Elbow + Silhouette | picks k=4 |
| 6 | Cluster Labeling | maps clusters → High-Value / Regular / Occasional / At-Risk (ranked automatically, not hardcoded) |
| 7 | Visualization | 3D scatter + 2D scatter of segments |
| 8 | Save model | `rfm_kmeans_model.pkl`, `rfm_scaler.pkl`, `cluster_label_map.pkl` |
| 9 | Recommendation system | cosine similarity → compact top-20 lookup → `item_similarity.pkl` |

## Step 2 — Run the Streamlit app (10 min)

```bash
streamlit run streamlit_app.py
```

Two tabs:
- **Product Recommendation** — try `WHITE HANGING HEART T-LIGHT HOLDER` or `HAND WARMER` (both exist in your dataset)
- **Customer Segmentation** — try Recency=5, Frequency=50, Monetary=5000 (should show High-Value) vs Recency=300, Frequency=1, Monetary=50 (should show At-Risk)

## Step 3 — Polish & sanity-check (20 min)

- Look at the EDA plots — UK dominates transaction volume (expected for this dataset)
- Add 2–3 of your own observations under the cluster summary table in the notebook
- Confirm the Streamlit predictions feel right for obviously high-value vs obviously at-risk inputs

## Step 4 — Package for submission (10 min)

Submit:
1. `Shopper_Spectrum_Analysis.ipynb` — run "Run All" one final time so outputs/plots are saved in the file
2. `streamlit_app.py` + the 4 `.pkl` files
3. `requirements.txt`
4. Optional: a short note describing your segment interpretations + screenshots of the running app

## Key technical decisions (so you can explain them if asked)

- **KMeans, k=4** — chosen to match the project's 4 named segments; elbow/silhouette computed for k=2–10 to justify it.
- **log1p before scaling** — RFM data has extreme outliers (one customer spent £280k vs a median of £669); without log-transform, KMeans puts ~96% of customers in one cluster. Log-transform gives a realistic, balanced 4-way split.
- **Cluster → label mapping computed by ranking**, not hardcoded — robust to cluster-order changes on re-runs.
- **Top-20 similarity lookup instead of full matrix** — same recommendations, but the saved file is 1.3MB instead of 115MB+.

## If you hit a wall

- **Streamlit can't find `.pkl` files** → make sure you `cd` into the `shopper-spectrum` folder before running `streamlit run streamlit_app.py`.
- **Notebook runs slow on Step 9 (pivot table)** → 4,338 customers × 3,877 products is fine (~17M cells), should take well under a minute.
- **Re-running the notebook changes segment sizes slightly** → KMeans has randomness in initialization; `random_state=42` is set everywhere so results should be stable, but cluster *numbers* (0,1,2,3) may shuffle — that's why labels are computed by ranking, not by hardcoded cluster ID.

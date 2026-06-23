"""
Shopper Spectrum - Streamlit App
=================================
Two modules as required by the project spec:
1. Product Recommendation Module (item-based collaborative filtering)
2. Customer Segmentation Module (RFM -> KMeans cluster -> segment label)

Run with:
    streamlit run streamlit_app.py

Expects these files in the SAME folder (produced by the notebook, Step 8 & 9):
    rfm_kmeans_model.pkl
    rfm_scaler.pkl
    cluster_label_map.pkl
    item_similarity.pkl
"""

import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Theme / styling
# ---------------------------------------------------------------------------
SEGMENT_INFO = {
    "High-Value": {
        "color": "#1B5E20",
        "bg": "#E8F5E9",
        "icon": "💎",
        "desc": "Recent, frequent, big spenders — your best customers.",
        "action": "Reward with loyalty perks, early access, and VIP treatment.",
    },
    "Regular": {
        "color": "#0D47A1",
        "bg": "#E3F2FD",
        "icon": "🛍️",
        "desc": "Steady purchasers who buy fairly often, but aren't top spenders.",
        "action": "Upsell and cross-sell to grow their basket size.",
    },
    "Occasional": {
        "color": "#E65100",
        "bg": "#FFF3E0",
        "icon": "🕓",
        "desc": "Infrequent buyers who purchase now and then.",
        "action": "Re-engage with targeted promotions and reminders.",
    },
    "At-Risk": {
        "color": "#B71C1C",
        "bg": "#FFEBEE",
        "icon": "⚠️",
        "desc": "Haven't purchased in a long time — at risk of churning.",
        "action": "Launch win-back campaigns with discounts or personalized outreach.",
    },
}

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 2rem; }
    .seg-card {
        border-radius: 14px;
        padding: 24px;
        text-align: center;
    }
    .seg-title { font-size: 28px; font-weight: 800; margin-bottom: 4px; }
    .seg-desc { font-size: 15px; opacity: 0.9; margin-bottom: 10px; }
    .seg-action { font-size: 14px; font-style: italic; }
    .product-card {
        border: 1px solid #e0e0e0;
        border-radius: 12px;
        padding: 16px 12px;
        min-height: 130px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        background: #fafafa;
        transition: transform 0.15s ease;
    }
    .product-card:hover { transform: translateY(-3px); box-shadow: 0 4px 12px rgba(0,0,0,0.08); }
    .product-name { font-size: 13px; font-weight: 600; line-height: 1.3; min-height: 50px; }
    .product-score { font-size: 12px; color: #888; margin-top: 8px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Load artifacts (cached so they only load once per session)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models...")
def load_artifacts():
    with open("rfm_kmeans_model.pkl", "rb") as f:
        kmeans = pickle.load(f)
    with open("rfm_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("cluster_label_map.pkl", "rb") as f:
        cluster_to_label = pickle.load(f)
    with open("item_similarity.pkl", "rb") as f:
        item_similarity_lookup = pickle.load(f)  # {product: [(similar_product, score), ...]}
    return kmeans, scaler, cluster_to_label, item_similarity_lookup


missing_file = None
try:
    kmeans, scaler, cluster_to_label, item_similarity_lookup = load_artifacts()
    artifacts_loaded = True
    if isinstance(item_similarity_lookup, dict):
        product_list = sorted(item_similarity_lookup.keys())
    else:
        product_list = sorted(item_similarity_lookup.index.tolist())
except FileNotFoundError as e:
    artifacts_loaded = False
    missing_file = str(e)
    product_list = []


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def search_products(query: str, limit: int = 15):
    """Case-insensitive substring search over all known product names."""
    if not query.strip():
        return []
    q = query.strip().upper()
    matches = [p for p in product_list if q in p.upper()]
    return matches[:limit]


def recommend_products(product_name: str, top_n: int = 5):
    """Return top_n (product, similarity_score) tuples for an exact product name.

    Supports two saved formats:
    - New (compact): dict {product: [(similar_product, score), ...]}
    - Legacy (full matrix): pandas DataFrame, product x product cosine similarity
    """
    if isinstance(item_similarity_lookup, dict):
        if product_name not in item_similarity_lookup:
            return []
        return list(item_similarity_lookup[product_name][:top_n])

    # Legacy full-matrix DataFrame fallback
    if product_name not in item_similarity_lookup.index:
        return []
    scores = item_similarity_lookup[product_name].drop(product_name).sort_values(ascending=False)
    top = scores.head(top_n)
    return list(zip(top.index.tolist(), top.values.tolist()))


def predict_segment(recency: float, frequency: float, monetary: float):
    """Apply the same log1p + scaling used in training, predict KMeans cluster, map to a label."""
    raw = np.array([[recency, frequency, monetary]])
    log_transformed = np.log1p(raw)
    X = scaler.transform(log_transformed)
    cluster = kmeans.predict(X)[0]
    label = cluster_to_label.get(cluster, f"Cluster {cluster}")
    return label, cluster


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛒 Shopper Spectrum")
    st.caption("Customer Segmentation & Product Recommendations")
    st.markdown("---")
    st.markdown("### 📖 Segment Guide")
    for seg, info in SEGMENT_INFO.items():
        st.markdown(
            f"**{info['icon']} {seg}** — {info['desc']}",
            help=info["action"],
        )
    st.markdown("---")
    st.markdown("### ℹ️ How it works")
    st.caption(
        "**Recommendations:** item-based collaborative filtering using cosine "
        "similarity on customer purchase history.\n\n"
        "**Segmentation:** RFM features (Recency, Frequency, Monetary) → "
        "log-transform → scaling → KMeans clustering."
    )
    if artifacts_loaded:
        st.success(f"✅ Models loaded · {len(product_list):,} products indexed")
    else:
        st.error("❌ Models not loaded")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
st.title("🛒 Shopper Spectrum")
st.caption("Customer Segmentation and Product Recommendations in E-Commerce")

if not artifacts_loaded:
    st.error(
        "**Required model file not found.**\n\n"
        "Run the notebook (Steps 8 & 9) first, then make sure these files are "
        "in this same folder as `streamlit_app.py`:\n\n"
        "- `rfm_kmeans_model.pkl`\n- `rfm_scaler.pkl`\n- `cluster_label_map.pkl`\n- `item_similarity.pkl`\n\n"
        f"Details: `{missing_file}`"
    )
    st.stop()

tab1, tab2 = st.tabs(["🎯 Product Recommendation", "🎯 Customer Segmentation"])

# --- Module 1: Product Recommendation ---
with tab1:
    st.subheader("Find similar products")
    st.write("Search for a product and get 5 similar products based on collaborative filtering.")

    col_search, col_n = st.columns([4, 1])
    with col_search:
        query = st.text_input(
            "Product name",
            placeholder="Start typing... e.g. HEART, HAND WARMER, LANTERN",
            label_visibility="collapsed",
        )
    with col_n:
        top_n = st.selectbox("Show", [3, 5, 8, 10], index=1, label_visibility="collapsed")

    selected_product = None
    if query.strip():
        matches = search_products(query)
        if not matches:
            st.warning("No products matched that search. Try a shorter or different keyword.")
        else:
            selected_product = st.selectbox(
                f"{len(matches)} match(es) found — pick one:", matches
            )

    if selected_product and st.button("Get Recommendations", type="primary"):
        with st.spinner("Finding similar products..."):
            recs = recommend_products(selected_product, top_n=top_n)

        if not recs:
            st.error("No similarity data available for this product.")
        else:
            st.success(f"Recommendations for: **{selected_product}**")
            cols = st.columns(len(recs))
            max_score = max(score for _, score in recs) or 1.0
            for col, (name, score) in zip(cols, recs):
                with col:
                    pct = int(round(score / max_score * 100))
                    st.markdown(
                        f"""
                        <div class="product-card">
                            <div class="product-name">{name}</div>
                            <div>
                                <div style="background:#e0e0e0; border-radius:6px; height:6px; overflow:hidden;">
                                    <div style="background:#1565C0; width:{pct}%; height:6px;"></div>
                                </div>
                                <div class="product-score">similarity: {score:.2f}</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            with st.expander("View as table"):
                st.dataframe(
                    pd.DataFrame(recs, columns=["Product", "Similarity Score"]),
                    use_container_width=True,
                    hide_index=True,
                )

# --- Module 2: Customer Segmentation ---
with tab2:
    st.subheader("Predict a customer's segment")
    st.write("Enter a customer's RFM values to predict which segment they belong to.")

    col1, col2, col3 = st.columns(3)
    with col1:
        recency = st.number_input(
            "Recency (days since last purchase)", min_value=0, value=30, step=1,
            help="Lower is better — means the customer bought recently."
        )
    with col2:
        frequency = st.number_input(
            "Frequency (number of purchases)", min_value=0, value=5, step=1,
            help="Higher is better — total number of distinct orders."
        )
    with col3:
        monetary = st.number_input(
            "Monetary (total spend)", min_value=0.0, value=200.0, step=10.0,
            help="Higher is better — total amount spent historically."
        )

    st.caption("Quick examples:")
    ex1, ex2, ex3, ex4 = st.columns(4)
    example_clicked = None
    with ex1:
        if st.button("💎 High-Value example"):
            example_clicked = (5, 50, 5000)
    with ex2:
        if st.button("🛍️ Regular example"):
            example_clicked = (30, 6, 800)
    with ex3:
        if st.button("🕓 Occasional example"):
            example_clicked = (60, 2, 300)
    with ex4:
        if st.button("⚠️ At-Risk example"):
            example_clicked = (300, 1, 50)

    if example_clicked:
        recency, frequency, monetary = example_clicked

    if st.button("Predict Cluster", type="primary") or example_clicked:
        label, cluster_id = predict_segment(recency, frequency, monetary)
        info = SEGMENT_INFO.get(label, {
            "color": "#555555", "bg": "#f0f0f0", "icon": "📊",
            "desc": "", "action": ""
        })

        st.markdown(
            f"""
            <div class="seg-card" style="background:{info['bg']};">
                <div class="seg-title" style="color:{info['color']};">{info['icon']} {label}</div>
                <div class="seg-desc" style="color:{info['color']};">{info['desc']}</div>
                <div class="seg-action" style="color:{info['color']};">💡 {info['action']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Recency", f"{recency} days")
        m2.metric("Frequency", f"{frequency} orders")
        m3.metric("Monetary", f"${monetary:,.2f}")

        st.caption(f"Internal cluster id: {cluster_id}")

st.markdown("---")
st.caption("Shopper Spectrum • Built with Streamlit, scikit-learn, and pandas")
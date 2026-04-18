"""
=============================================================
FILE: frontend/app.py
PURPOSE: Streamlit web application — the shopkeeper's UI.
         No sidebar — all inputs are on the main page.
=============================================================
"""

import streamlit as st
import pandas as pd
import sys
import os
import plotly.graph_objects as go

# ─────────────────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ShopSmart AI — Product Decision Support",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────
# Hide EVERYTHING Streamlit adds (toolbar, header, sidebar arrow)
# ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Hide toolbar, header, footer, sidebar and its toggle arrow */
    div[data-testid="stToolbar"]                 { display: none !important; }
    div[data-testid="stDecoration"]              { display: none !important; }
    div[data-testid="stSidebarCollapsedControl"] { display: none !important; }
    section[data-testid="stSidebar"]             { display: none !important; }
    #MainMenu                                    { display: none !important; }
    header                                       { display: none !important; }
    footer                                       { display: none !important; }

    /* Remove top padding Streamlit adds for the header */
    .block-container { padding-top: 1.5rem !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# Path setup
# ─────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)
os.chdir(ROOT)

# ─────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

    .stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }

    .hero-header {
        background: linear-gradient(90deg, #f7971e, #ffd200);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Syne', sans-serif;
        font-size: 2.6rem;
        font-weight: 800;
        line-height: 1.1;
        margin: 0;
    }
    .hero-sub {
        color: #a0a0b8;
        font-size: 1rem;
        font-weight: 300;
        margin-top: 0.3rem;
    }

    .input-card {
        background: #1a1a2e;
        border: 1px solid #302b6388;
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1rem;
        height: 100%;
    }

    .section-title {
        font-family: 'Syne', sans-serif;
        font-size: 0.85rem;
        font-weight: 700;
        color: #f7971e;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        margin-bottom: 0.8rem;
    }

    .result-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #f7971e44;
        border-radius: 16px;
        padding: 1.8rem 2rem;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(247,151,30,0.15);
    }
    .result-card .winner {
        font-family: 'Syne', sans-serif;
        font-size: 2.2rem;
        font-weight: 800;
        color: #ffd200;
    }
    .result-card .units { font-size: 1.1rem; color: #a0a0b8; }

    .metric-box {
        background: #1a1a2e;
        border: 1px solid #302b63;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }

    .stButton > button {
        background: linear-gradient(90deg, #f7971e, #ffd200) !important;
        color: #0f0c29 !important;
        font-family: 'Syne', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.6rem 2rem !important;
        width: 100%;
        transition: transform 0.15s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(247,151,30,0.4) !important;
    }

    hr { border-color: #302b63; margin: 1.2rem 0; }
    label { color: #c0c0d8 !important; font-size: 0.88rem !important; }

    div[data-baseweb="select"] > div {
        background-color: #12122a !important;
        border-color: #302b63 !important;
        color: #e0e0f0 !important;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────────────────
@st.cache_resource
def load_predictor():
    try:
        from model.predictor import SalesPredictor
        return SalesPredictor(), None
    except FileNotFoundError as e:
        return None, str(e)
    except Exception as e:
        return None, f"Unexpected error: {e}"


# ─────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────
PRODUCT_CATEGORIES = ["Cooking Oil", "Flour", "Sugar", "Rice", "Spices", "Tea", "Biscuits", "Soap"]
REGIONS     = ["JBD", "Lahore", "Karachi", "Peshawar", "Multan", "Faisalabad", "Rawalpindi", "Quetta"]
SEASONS     = ["Summer", "Winter", "Monsoon", "Spring"]
SHELF_POS   = ["Eye Level", "Top", "Bottom"]
STORE_SIZES = ["Small", "Medium", "Large"]
POP_DENSITY = ["Low", "Medium", "High"]


# ─────────────────────────────────────────────────────────
# Chart helpers
# ─────────────────────────────────────────────────────────
def make_ranking_chart(ranking):
    companies = [r[0] for r in ranking]
    units     = [r[1] for r in ranking]
    colors    = ["#ffd200" if i == 0 else "#5a4fcf" for i in range(len(companies))]
    fig = go.Figure(go.Bar(
        x=companies, y=units, marker_color=colors,
        text=[f"{u} units" for u in units],
        textposition="outside",
        textfont=dict(color="#e0e0f0", size=13),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(26,26,46,0.8)",
        font=dict(color="#c0c0d8", family="DM Sans"),
        xaxis=dict(showgrid=False, tickfont=dict(size=13, color="#e0e0f0")),
        yaxis=dict(showgrid=True, gridcolor="#302b63", tickfont=dict(color="#a0a0b8")),
        margin=dict(t=30, b=10, l=10, r=10),
        height=300, showlegend=False,
    )
    return fig


def make_gauge(confidence):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=min(max(confidence, 0), 100),
        number=dict(suffix="%", font=dict(color="#ffd200", size=28)),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor="#a0a0b8"),
            bar=dict(color="#f7971e"),
            bgcolor="rgba(26,26,46,0.8)",
            borderwidth=0,
            steps=[
                dict(range=[0,  33], color="#1a1a2e"),
                dict(range=[33, 66], color="#24243e"),
                dict(range=[66,100], color="#302b63"),
            ],
            threshold=dict(line=dict(color="#ffd200", width=3), thickness=0.75, value=confidence),
        ),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c0c0d8"),
        height=200,
        margin=dict(t=10, b=10, l=10, r=10),
    )
    return fig


# ═══════════════════════════════════════════════════════
#  APP LAYOUT
# ═══════════════════════════════════════════════════════

# ── Hero ──────────────────────────────────────────────
st.markdown("""
<p class='hero-header'>🛒 ShopSmart AI</p>
<p class='hero-sub'>ML-powered product decision support for shopkeepers · Semester 4 Project</p>
""", unsafe_allow_html=True)
st.markdown("---")

# ── Load predictor ─────────────────────────────────────
predictor, load_error = load_predictor()

if load_error:
    st.error("⚠️ Model not loaded. Please train first.")
    st.code("python model/train_model.py", language="bash")
    st.info("Run the above command in your terminal, then refresh this page.")
    if st.button("🚀 Train Model Now"):
        with st.spinner("Training... this may take 1–2 minutes"):
            try:
                from model.train_model import train
                train()
                st.success("✅ Training complete! Please refresh the page.")
            except Exception as e:
                st.error(f"Training failed: {e}")
    st.stop()


# ══════════════════════════════════════════════════════
#  INPUT SECTION — 3 cards side by side
# ══════════════════════════════════════════════════════
col_loc, col_prod, col_market = st.columns(3)

with col_loc:
    st.markdown("<div class='input-card'>", unsafe_allow_html=True)
    st.markdown("<p class='section-title'>📍 Shop & Location</p>", unsafe_allow_html=True)
    region   = st.selectbox("Region / Area", REGIONS, index=0)
    season   = st.selectbox("Current Season", SEASONS, index=1)
    store_sz = st.selectbox("Store Size", STORE_SIZES, index=1)
    pop_den  = st.selectbox("Population Density", POP_DENSITY, index=2)
    st.markdown("</div>", unsafe_allow_html=True)

with col_prod:
    st.markdown("<div class='input-card'>", unsafe_allow_html=True)
    st.markdown("<p class='section-title'>📦 Product Details</p>", unsafe_allow_html=True)
    product_cat = st.selectbox("Product Category", PRODUCT_CATEGORIES, index=0)
    price       = st.slider("Selling Price (PKR)", 50, 2000, 350, 10)
    discount    = st.slider("Discount Offered (%)", 0.0, 30.0, 5.0, 0.5)
    st.markdown("</div>", unsafe_allow_html=True)

with col_market:
    st.markdown("<div class='input-card'>", unsafe_allow_html=True)
    st.markdown("<p class='section-title'>🏪 Shelf & Market</p>", unsafe_allow_html=True)
    shelf    = st.selectbox("Shelf Position", SHELF_POS, index=0)
    comp_cnt = st.slider("Nearby Competitors", 1, 15, 3)
    mkt_spnd = st.slider("Marketing Spend / Month (PKR)", 0, 50000, 5000, 500)
    st.markdown("</div>", unsafe_allow_html=True)

# ── Predict button — centred ────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
_, btn_col, _ = st.columns([2, 2, 2])
with btn_col:
    predict_btn = st.button("🔮 Predict Best Company", use_container_width=True)

st.markdown("---")


# ══════════════════════════════════════════════════════
#  RESULTS SECTION
# ══════════════════════════════════════════════════════
if not predict_btn:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""<div class='metric-box'>
            <div style='font-size:2rem'>🌿</div>
            <div style='color:#ffd200;font-weight:700'>Random Forest</div>
            <div style='color:#a0a0b8;font-size:0.85rem'>200-tree ensemble model</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class='metric-box'>
            <div style='font-size:2rem'>📊</div>
            <div style='color:#ffd200;font-weight:700'>2,000 Records</div>
            <div style='color:#a0a0b8;font-size:0.85rem'>Synthetic training data</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class='metric-box'>
            <div style='font-size:2rem'>🏬</div>
            <div style='color:#ffd200;font-weight:700'>8 Categories</div>
            <div style='color:#a0a0b8;font-size:0.85rem'>Cooking Oil, Tea, Rice…</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("""
    <br>
    <div style='background:#1a1a2e;border:1px solid #302b63;border-radius:12px;
                padding:1.5rem;color:#a0a0b8;text-align:center'>
        Fill in the three input cards above and click
        <b style='color:#ffd200'>Predict Best Company</b> to get your AI recommendation.
    </div>
    """, unsafe_allow_html=True)

else:
    with st.spinner("🌲 Running 200 decision trees..."):
        try:
            result = predictor.predict_best_company(
                region             = region,
                product_category   = product_cat,
                season             = season,
                price              = float(price),
                discount_percent   = float(discount),
                shelf_position     = shelf,
                store_size         = store_sz,
                population_density = pop_den,
                competitor_count   = int(comp_cnt),
                marketing_spend    = float(mkt_spnd),
            )
        except Exception as e:
            st.error(f"Prediction error: {e}")
            st.stop()

    # Winner banner
    st.markdown(f"""
    <div class='result-card'>
        <div style='color:#a0a0b8;font-size:0.9rem;text-transform:uppercase;
                    letter-spacing:0.1em;margin-bottom:0.3rem'>
            🏆 Recommended Company for {product_cat} in {region}
        </div>
        <div class='winner'>{result['best_company']}</div>
        <div class='units'>Expected sales: ~{result['best_units']} units/month</div>
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("🥇 Best Company",     result["best_company"])
    m2.metric("📦 Predicted Units",  f"{result['best_units']} / month")
    m3.metric("💡 Edge over others", f"+{result['confidence']}%")

    st.markdown("---")

    left_col, right_col = st.columns([3, 2])
    with left_col:
        st.markdown("<p class='section-title'>📊 Company Sales Ranking</p>", unsafe_allow_html=True)
        st.plotly_chart(make_ranking_chart(result["ranking"]), use_container_width=True)
    with right_col:
        st.markdown("<p class='section-title'>🎯 Recommendation Confidence</p>", unsafe_allow_html=True)
        st.plotly_chart(make_gauge(result["confidence"]), use_container_width=True)
        st.markdown(f"""
        <div style='color:#a0a0b8;font-size:0.85rem;text-align:center'>
            The winner is <b style='color:#ffd200'>{result['confidence']}%</b>
            above the average of competing companies.
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<p class='section-title'>📋 Full Breakdown</p>", unsafe_allow_html=True)
    df_results = pd.DataFrame(result["ranking"], columns=["Company", "Predicted Units/Month"])
    df_results["Rank"] = ["🥇", "🥈", "🥉"] + ["  "] * max(0, len(df_results) - 3)
    st.dataframe(df_results[["Rank", "Company", "Predicted Units/Month"]],
                 use_container_width=True, hide_index=True)

    st.markdown("---")
    st.info(f"""
    **💡 AI Insight for {region}:**
    Based on your inputs — {store_sz.lower()} store, {pop_den.lower()} population density,
    {comp_cnt} nearby competitors, and {discount}% discount —
    **{result['best_company']}** shows the strongest predicted sales performance
    for **{product_cat}** in **{region}** during the **{season}** season.
    """)

    ca, cb = st.columns(2)
    with ca:
        csv = df_results.to_csv(index=False).encode()
        st.download_button("⬇️ Download Results as CSV", csv,
                           file_name=f"recommendation_{region}_{product_cat}.csv",
                           mime="text/csv", use_container_width=True)
    with cb:
        if st.button("🔄 Run Another Prediction", use_container_width=True):
            st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align:center;color:#555580;font-size:0.8rem'>
    ShopSmart AI · Semester 4 ML Project · Built with Random Forest + Streamlit
</div>
""", unsafe_allow_html=True)
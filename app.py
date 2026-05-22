"""
Melbourne Housing Price Predictor
Streamlit web demo — uses pre-trained XGBoost, Random Forest, and Ridge pipelines.
Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Melbourne Housing Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Page background */
.stApp {
    background: linear-gradient(135deg, #0f1923 0%, #1a2d40 50%, #0d2136 100%);
    min-height: 100vh;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a1628 0%, #102040 100%);
    border-right: 1px solid rgba(100,180,255,0.15);
}
[data-testid="stSidebar"] * { color: #c8dff0 !important; }
[data-testid="stSidebar"] .stSlider > div > div > div {
    background: linear-gradient(90deg, #1a6fa8, #00b4d8) !important;
}
[data-testid="stSidebar"] label { color: #7db8d8 !important; font-size: 0.82rem !important; font-weight: 500 !important; letter-spacing: 0.04em; text-transform: uppercase; }
[data-testid="stSidebar"] .stSelectbox > div > div { background: rgba(255,255,255,0.07) !important; border: 1px solid rgba(100,180,255,0.25) !important; color: #e0f0ff !important; }

/* Main content text */
.block-container { padding-top: 1.5rem; }
h1, h2, h3, h4 { font-family: 'DM Serif Display', serif !important; }

/* Hero */
.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 3rem;
    color: #ffffff;
    line-height: 1.15;
    margin-bottom: 0.2rem;
}
.hero-sub {
    font-family: 'DM Sans', sans-serif;
    font-size: 1rem;
    color: #7db8d8;
    font-weight: 300;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 1.8rem;
}

/* Prediction cards */
.pred-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(100,180,255,0.2);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    text-align: center;
    transition: all 0.3s ease;
    backdrop-filter: blur(8px);
}
.pred-card:hover {
    border-color: rgba(100,180,255,0.5);
    background: rgba(255,255,255,0.07);
    transform: translateY(-2px);
}
.pred-model-name {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #7db8d8;
    margin-bottom: 0.4rem;
    font-weight: 600;
}
.pred-price {
    font-family: 'DM Serif Display', serif;
    font-size: 2rem;
    color: #ffffff;
    line-height: 1.1;
}
.pred-price-best {
    font-family: 'DM Serif Display', serif;
    font-size: 2.6rem;
    color: #00d4aa;
    line-height: 1.1;
}
.pred-badge {
    display: inline-block;
    background: rgba(0,212,170,0.15);
    border: 1px solid rgba(0,212,170,0.4);
    color: #00d4aa;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    border-radius: 20px;
    padding: 2px 10px;
    margin-top: 0.3rem;
}

/* Range bar */
.range-bar-wrap {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(100,180,255,0.15);
    border-radius: 12px;
    padding: 1rem 1.4rem;
    margin-top: 0.6rem;
}
.range-label {
    font-size: 0.75rem;
    color: #7db8d8;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-weight: 600;
}
.range-val {
    font-family: 'DM Serif Display', serif;
    font-size: 1.15rem;
    color: #e8f4ff;
}

/* Feature importance card */
.fi-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(100,180,255,0.15);
    border-radius: 16px;
    padding: 1.2rem 1.4rem;
    margin-top: 1rem;
}

/* Metric chips */
.metric-chip {
    display: inline-block;
    background: rgba(26,111,168,0.25);
    border: 1px solid rgba(100,180,255,0.3);
    border-radius: 8px;
    padding: 0.35rem 0.9rem;
    font-size: 0.82rem;
    color: #a8d4f0;
    margin: 0.2rem;
    font-weight: 500;
}
.metric-chip span { color: #ffffff; font-weight: 600; }

/* Section header */
.section-header {
    font-family: 'DM Serif Display', serif;
    font-size: 1.4rem;
    color: #c8dff0;
    margin-bottom: 0.2rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid rgba(100,180,255,0.2);
}

/* Suburb tag */
.suburb-tag {
    display: inline-block;
    padding: 3px 14px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.tag-richmond  { background: rgba(76,114,176,0.3); border: 1px solid rgba(76,114,176,0.6); color: #8ab4f8; }
.tag-brunswick { background: rgba(85,168,104,0.3); border: 1px solid rgba(85,168,104,0.6); color: #86d9a2; }
.tag-stkilda  { background: rgba(196,78,82,0.3);  border: 1px solid rgba(196,78,82,0.6);  color: #f5a0a2; }

/* Divider */
hr { border-color: rgba(100,180,255,0.15) !important; }

/* Info box */
.info-box {
    background: rgba(0,180,216,0.08);
    border-left: 3px solid #00b4d8;
    border-radius: 0 8px 8px 0;
    padding: 0.7rem 1rem;
    font-size: 0.88rem;
    color: #a8d4f0;
    margin: 0.5rem 0;
}
</style>
""", unsafe_allow_html=True)


# ── Load models ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    base = os.path.dirname(__file__)
    models = {
        "XGBoost":          joblib.load(os.path.join(base, "model_xgb.pkl")),
        "Random Forest":    joblib.load(os.path.join(base, "model_rf.pkl")),
        "Ridge Regression": joblib.load(os.path.join(base, "model_ridge.pkl")),
    }
    meta = joblib.load(os.path.join(base, "meta.pkl"))
    return models, meta

models, meta = load_models()


# ── Sidebar — input controls ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:0.6rem 0 1.2rem 0'>
        <div style='font-family:"DM Serif Display",serif;font-size:1.35rem;color:#e0f0ff'>
            🏠 Property Details
        </div>
        <div style='font-size:0.77rem;color:#5a8fad;text-transform:uppercase;letter-spacing:0.07em;margin-top:0.1rem'>
            Configure your listing
        </div>
    </div>
    """, unsafe_allow_html=True)

    suburb = st.selectbox("Suburb", ["Richmond", "Brunswick", "St Kilda"])
    property_type = st.selectbox("Property Type", ["House", "Townhouse", "Apartment", "Unit"])

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.7rem;color:#4a7a9b;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.3rem'>Rooms</div>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        bedrooms  = st.number_input("Beds", 1, 6, 3)
    with col2:
        bathrooms = st.number_input("Baths", 1, 4, 2)
    car_spaces = st.slider("Car Spaces", 0, 3, 1)

    st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.7rem;color:#4a7a9b;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.3rem'>Size</div>", unsafe_allow_html=True)
    land_size_sqm  = st.slider("Land Size (sqm)", 60, 900, 300)
    house_size_sqm = st.slider("House Size (sqm)", 40, 600, 180)

    st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.7rem;color:#4a7a9b;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.3rem'>Property Age</div>", unsafe_allow_html=True)
    year_built = st.slider("Year Built", 1930, 2023, 1990)

    st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.7rem;color:#4a7a9b;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.3rem'>Location</div>", unsafe_allow_html=True)
    schools_nearby = st.slider("Schools Nearby (within 1km)", 0, 8, 3)
    dist_train_km  = st.slider("Distance to Train Station (km)", 0.1, 3.0, 0.8, 0.1)
    dist_cbd_km    = st.slider("Distance to CBD (km)", 1.5, 12.0, 4.5, 0.1)

    st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
    renovated = st.toggle("Recently Renovated", value=False)

    st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.7rem;color:#4a7a9b;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.3rem'>Sale Date</div>", unsafe_allow_html=True)
    sale_month = st.select_slider("Sale Month", options=list(range(1, 13)),
                                   format_func=lambda x: ["","Jan","Feb","Mar","Apr","May","Jun",
                                                           "Jul","Aug","Sep","Oct","Nov","Dec"][x])

    st.markdown("---")
    model_choice = st.selectbox("Primary Model", list(models.keys()), index=0)
    predict_btn  = st.button("✦ Predict Price", use_container_width=True, type="primary")


# ── Build input DataFrame ──────────────────────────────────────────────────────
age_years       = 2024 - year_built
beds_bath_ratio = bedrooms / (bathrooms + 0.1)
size_ratio      = house_size_sqm / (land_size_sqm + 1)

input_dict = {
    "suburb":          suburb,
    "property_type":   property_type,
    "bedrooms":        bedrooms,
    "bathrooms":       bathrooms,
    "car_spaces":      car_spaces,
    "land_size_sqm":   land_size_sqm,
    "house_size_sqm":  house_size_sqm,
    "year_built":      year_built,
    "age_years":       age_years,
    "schools_nearby":  schools_nearby,
    "dist_train_km":   dist_train_km,
    "dist_cbd_km":     dist_cbd_km,
    "renovated":       int(renovated),
    "sale_month":      sale_month,
    "beds_bath_ratio": beds_bath_ratio,
    "size_ratio":      size_ratio,
}
input_df = pd.DataFrame([input_dict])


# ── Predictions ────────────────────────────────────────────────────────────────
def predict_all(df):
    preds = {}
    for name, pipe in models.items():
        preds[name] = float(pipe.predict(df)[0])
    return preds

predictions = predict_all(input_df)
primary_pred = predictions[model_choice]

# Confidence interval: ±10% for XGBoost, ±14% for RF, ±18% for Ridge
ci_pct = {"XGBoost": 0.10, "Random Forest": 0.13, "Ridge Regression": 0.18}
lo = primary_pred * (1 - ci_pct[model_choice])
hi = primary_pred * (1 + ci_pct[model_choice])


# ── MAIN LAYOUT ────────────────────────────────────────────────────────────────

# Hero
suburb_tags = {"Richmond":"richmond","Brunswick":"brunswick","St Kilda":"stkilda"}
tag_cls = suburb_tags.get(suburb, "richmond")

st.markdown(f"""
<div style='margin-bottom:0.6rem'>
    <div class='hero-sub'>Melbourne · Residential Valuation Tool</div>
    <div class='hero-title'>Housing Price<br><i>Predictor</i></div>
    <div style='margin-top:0.8rem'>
        <span class='suburb-tag tag-{tag_cls}'>{suburb}</span>
        <span style='color:#4a7a9b;font-size:0.82rem;margin-left:0.6rem'>
            {property_type} &nbsp;·&nbsp; {bedrooms}bd {bathrooms}ba &nbsp;·&nbsp; {land_size_sqm} sqm
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ── Primary prediction + all models ──────────────────────────────────────────
col_main, col_models = st.columns([1.1, 1.9])

with col_main:
    st.markdown(f"""
    <div class='pred-card' style='border-color:rgba(0,212,170,0.4);padding:2rem'>
        <div class='pred-model-name'>{model_choice} — Estimated Price</div>
        <div class='pred-price-best'>${primary_pred:,.0f}</div>
        <div class='pred-badge'>✦ Primary Estimate</div>
        <div style='margin-top:1.2rem' class='range-bar-wrap'>
            <div style='display:flex;justify-content:space-between;align-items:center'>
                <div>
                    <div class='range-label'>Low</div>
                    <div class='range-val'>${lo:,.0f}</div>
                </div>
                <div style='color:#7db8d8;font-size:0.8rem'>
                    ±{int(ci_pct[model_choice]*100)}% CI
                </div>
                <div style='text-align:right'>
                    <div class='range-label'>High</div>
                    <div class='range-val'>${hi:,.0f}</div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_models:
    st.markdown("<div class='section-header'>All Model Estimates</div>", unsafe_allow_html=True)
    model_colors = {
        "XGBoost":          ("#00d4aa","rgba(0,212,170,0.12)"),
        "Random Forest":    ("#60b4f8","rgba(96,180,248,0.12)"),
        "Ridge Regression": ("#f0a060","rgba(240,160,96,0.12)"),
    }
    mcols = st.columns(3)
    for i, (name, pred) in enumerate(predictions.items()):
        accent, bg = model_colors[name]
        best_badge = '<div class="pred-badge">✦ Best Model</div>' if name == "XGBoost" else ""
        with mcols[i]:
            st.markdown(f"""
            <div class='pred-card' style='border-color:{accent}33;background:{bg}'>
                <div class='pred-model-name' style='color:{accent}'>{name}</div>
                <div class='pred-price'>${pred:,.0f}</div>
                {best_badge}
            </div>
            """, unsafe_allow_html=True)

    # Ensemble average
    ensemble = np.mean(list(predictions.values()))
    st.markdown(f"""
    <div style='margin-top:0.7rem;background:rgba(255,255,255,0.03);border:1px solid rgba(100,180,255,0.15);
                border-radius:12px;padding:0.9rem 1.2rem;display:flex;justify-content:space-between;align-items:center'>
        <div>
            <div style='font-size:0.75rem;text-transform:uppercase;letter-spacing:0.08em;color:#5a8fad;font-weight:600'>
                Ensemble Average (all 3 models)
            </div>
            <div style='font-family:"DM Serif Display",serif;font-size:1.5rem;color:#c8dff0'>
                ${ensemble:,.0f}
            </div>
        </div>
        <div style='font-size:0.75rem;color:#4a7a9b;text-align:right'>
            Spread<br>
            <span style='color:#c8dff0;font-weight:600'>
                ${max(predictions.values()) - min(predictions.values()):,.0f}
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ── Bottom row: feature impact + bar chart ─────────────────────────────────────
col_fi, col_chart = st.columns([1, 1])

with col_fi:
    st.markdown("<div class='section-header'>Property Summary</div>", unsafe_allow_html=True)

    suburb_medians = {"Richmond": 1_050_000, "Brunswick": 870_000, "St Kilda": 920_000}
    median = suburb_medians[suburb]
    delta  = primary_pred - median
    delta_pct = delta / median * 100
    delta_col = "#00d4aa" if delta >= 0 else "#f08080"
    delta_sym = "▲" if delta >= 0 else "▼"

    st.markdown(f"""
    <div class='fi-card'>
        <div style='display:flex;justify-content:space-between;margin-bottom:0.9rem'>
            <div>
                <div style='font-size:0.7rem;text-transform:uppercase;letter-spacing:0.07em;color:#5a8fad'>vs Suburb Median</div>
                <div style='font-family:"DM Serif Display",serif;font-size:1.3rem;color:{delta_col}'>
                    {delta_sym} ${abs(delta):,.0f} ({abs(delta_pct):.1f}%)
                </div>
            </div>
            <div style='text-align:right'>
                <div style='font-size:0.7rem;text-transform:uppercase;letter-spacing:0.07em;color:#5a8fad'>{suburb} Median</div>
                <div style='font-family:"DM Serif Display",serif;font-size:1.3rem;color:#c8dff0'>${median:,.0f}</div>
            </div>
        </div>
        <hr style='margin:0.5rem 0;border-color:rgba(100,180,255,0.1)'/>
        <div style='display:grid;grid-template-columns:1fr 1fr;gap:0.5rem;margin-top:0.6rem'>
    """, unsafe_allow_html=True)

    chips = [
        ("Bedrooms", bedrooms),
        ("Bathrooms", bathrooms),
        ("Car Spaces", car_spaces),
        ("Land", f"{land_size_sqm} sqm"),
        ("Floor Area", f"{house_size_sqm:.0f} sqm"),
        ("Age", f"{age_years} yrs"),
        ("Schools Nearby", schools_nearby),
        ("Train Distance", f"{dist_train_km} km"),
        ("CBD Distance", f"{dist_cbd_km} km"),
        ("Renovated", "Yes ✓" if renovated else "No"),
    ]
    chip_html = ""
    for label, val in chips:
        chip_html += f"<div class='metric-chip'>{label}: <span>{val}</span></div> "
    st.markdown(chip_html + "</div></div>", unsafe_allow_html=True)

with col_chart:
    st.markdown("<div class='section-header'>Model Comparison</div>", unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(6, 3.2))
    fig.patch.set_facecolor("none")
    ax.set_facecolor("none")

    names  = list(predictions.keys())
    values = [predictions[n] / 1e6 for n in names]
    bar_colors = ["#00d4aa", "#60b4f8", "#f0a060"]

    bars = ax.barh(names, values, color=bar_colors, height=0.5,
                   edgecolor="none", alpha=0.9)

    # Ensemble line
    ax.axvline(ensemble / 1e6, color="#ffffff", linewidth=1.2,
               linestyle="--", alpha=0.4, label=f"Ensemble ${ensemble/1e6:.2f}M")

    for bar, val in zip(bars, values):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"${val:.2f}M", va="center", ha="left",
                color="#e0f0ff", fontsize=9.5, fontweight="600",
                fontfamily="DejaVu Sans")

    ax.set_xlabel("Predicted Price (AUD millions)", color="#7db8d8", fontsize=9)
    ax.tick_params(colors="#7db8d8", labelsize=9)
    ax.spines[:].set_visible(False)
    ax.xaxis.set_tick_params(color="none")
    for spine in ax.spines.values():
        spine.set_color("none")
    ax.set_xlim(0, max(values) * 1.22)
    ax.grid(axis="x", color="rgba(100,180,255,0.08)", linewidth=0.6)
    ax.legend(fontsize=8, labelcolor="#7db8d8", framealpha=0,
              loc="lower right")

    plt.tight_layout(pad=0.5)
    st.pyplot(fig, use_container_width=True)
    plt.close()

st.markdown("---")

# ── Price sensitivity analysis ─────────────────────────────────────────────────
with st.expander("📊 Price Sensitivity Analysis", expanded=False):
    st.markdown("<div style='color:#7db8d8;font-size:0.85rem;margin-bottom:1rem'>How does price change as individual features vary?</div>", unsafe_allow_html=True)

    sensitivity_feature = st.selectbox(
        "Feature to vary",
        ["bedrooms", "bathrooms", "land_size_sqm", "house_size_sqm",
         "dist_cbd_km", "dist_train_km", "schools_nearby", "car_spaces"],
        index=0
    )

    ranges = {
        "bedrooms":        (1, 6, 1),
        "bathrooms":       (1, 4, 1),
        "land_size_sqm":   (60, 900, 20),
        "house_size_sqm":  (40, 600, 20),
        "dist_cbd_km":     (1.5, 12.0, 0.5),
        "dist_train_km":   (0.1, 3.0, 0.1),
        "schools_nearby":  (0, 8, 1),
        "car_spaces":      (0, 3, 1),
    }
    lo_r, hi_r, step_r = ranges[sensitivity_feature]
    feat_vals = np.arange(lo_r, hi_r + step_r, step_r)

    sensitivity_preds = []
    for v in feat_vals:
        row = input_dict.copy()
        row[sensitivity_feature] = v
        row["age_years"]       = 2024 - row["year_built"]
        row["beds_bath_ratio"] = row["bedrooms"] / (row["bathrooms"] + 0.1)
        row["size_ratio"]      = row["house_size_sqm"] / (row["land_size_sqm"] + 1)
        tmp_df = pd.DataFrame([row])
        sensitivity_preds.append(models[model_choice].predict(tmp_df)[0])

    fig2, ax2 = plt.subplots(figsize=(10, 3.5))
    fig2.patch.set_facecolor("none")
    ax2.set_facecolor("none")

    ax2.plot(feat_vals, np.array(sensitivity_preds) / 1e6,
             color="#00d4aa", linewidth=2.5, zorder=3)
    ax2.fill_between(feat_vals, np.array(sensitivity_preds) / 1e6,
                     alpha=0.12, color="#00d4aa")

    # Mark current value
    cur_val = input_dict[sensitivity_feature]
    cur_pred = models[model_choice].predict(input_df)[0] / 1e6
    ax2.scatter([cur_val], [cur_pred], color="#ffffff", s=70, zorder=5,
                edgecolors="#00d4aa", linewidths=2)
    ax2.annotate(f"Current\n${cur_pred:.2f}M",
                 (cur_val, cur_pred),
                 xytext=(10, 10), textcoords="offset points",
                 color="#e0f0ff", fontsize=8.5,
                 arrowprops=dict(arrowstyle="->", color="#7db8d8", lw=1))

    ax2.set_xlabel(sensitivity_feature.replace("_"," ").title(), color="#7db8d8", fontsize=9.5)
    ax2.set_ylabel("Predicted Price (AUD M)", color="#7db8d8", fontsize=9.5)
    ax2.set_title(f"Price vs {sensitivity_feature.replace('_',' ').title()} ({model_choice})",
                  color="#c8dff0", fontsize=11, fontfamily="DejaVu Serif", style="italic")
    ax2.tick_params(colors="#7db8d8", labelsize=8.5)
    ax2.spines[:].set_visible(False)
    ax2.grid(color="rgba(100,180,255,0.08)", linewidth=0.6)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:.1f}M"))
    plt.tight_layout(pad=0.4)
    st.pyplot(fig2, use_container_width=True)
    plt.close()

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='margin-top:2rem;padding:1rem 0;border-top:1px solid rgba(100,180,255,0.1);
            display:flex;justify-content:space-between;align-items:center'>
    <div style='color:#3a6a8a;font-size:0.75rem'>
        Melbourne Housing Price Predictor &nbsp;·&nbsp; 162 training listings &nbsp;·&nbsp;
        Richmond · Brunswick · St Kilda
    </div>
    <div style='color:#3a6a8a;font-size:0.75rem'>
        Models: XGBoost · Random Forest · Ridge &nbsp;·&nbsp; 5-fold CV R² ≈ 0.87
    </div>
</div>
""", unsafe_allow_html=True)

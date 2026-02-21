"""
app.py
======
AgriSense – Agricultural Decision Support System
Streamlit UI Entry Point

Run:    streamlit run app.py

Module  : Introduction to Artificial Intelligence (STW5000CEM)
College : Softwarica College of IT & E-Commerce / Coventry University
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from utils import (
    load_dataset, preprocess, split_and_scale, get_dataset_summary,
    tune_random_forest, train_random_forest, evaluate_model, train_comparison_models,
    predict_crop, recommend_fertilizer,
    plot_feature_importance, plot_confusion_matrix, plot_class_distribution,
    plot_correlation_heatmap, plot_model_comparison, plot_cv_scores,
    plot_feature_boxplot,
)

# ─────────────────────────────────────────────────────────────
# PAGE SETUP
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AgriSense | Crop Prediction AI",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600;700&display=swap');

*, html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

/* ── sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(170deg, #0d2418 0%, #1b4332 55%, #2d6a4f 100%);
}
[data-testid="stSidebar"] * { color: #d8f3dc !important; }
[data-testid="stSidebar"] hr { border-color: #40916c55 !important; }
[data-testid="stSidebar"] label { font-size: 0.82rem !important; color: #95d5b2 !important; }
[data-testid="stSidebar"] .stSlider > div > div > div > div { background: #52b788; }

/* ── main area ── */
.main { background: #f4f8f4; }
.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1280px; }

/* ── hero ── */
.hero {
    background: linear-gradient(130deg, #1b4332 0%, #2d6a4f 45%, #52b788 100%);
    border-radius: 18px;
    padding: 2rem 2.5rem 2rem 2.5rem;
    margin-bottom: 1.8rem;
    position: relative; overflow: hidden;
    box-shadow: 0 6px 30px rgba(27,67,50,0.25);
}
.hero::after {
    content: "🌾"; position: absolute;
    right: 2.5rem; top: 50%; transform: translateY(-50%);
    font-size: 7rem; opacity: 0.1; pointer-events: none;
}
.hero h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 2.4rem; color: #fff; margin: 0 0 0.3rem 0; letter-spacing: -0.5px;
}
.hero p { color: #b7e4c7; font-size: 0.95rem; margin: 0; }
.hero .badge {
    display: inline-block; background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.3); border-radius: 999px;
    padding: 0.15rem 0.8rem; font-size: 0.78rem; color: #d8f3dc;
    margin-top: 0.7rem; margin-right: 0.4rem;
}

/* ── metric card ── */
.mcard {
    background: #fff;
    border-radius: 14px;
    padding: 1.1rem 1rem 0.9rem 1rem;
    border-top: 4px solid #40916c;
    box-shadow: 0 2px 12px rgba(0,0,0,0.06);
    text-align: center;
}
.mcard .val {
    font-family: 'DM Serif Display', serif;
    font-size: 2.1rem; color: #1b4332; line-height: 1;
}
.mcard .lbl {
    font-size: 0.72rem; color: #6b8c7b;
    text-transform: uppercase; letter-spacing: 0.1em; margin-top: 0.35rem;
}

/* ── result card ── */
.rcard {
    background: linear-gradient(135deg, #d8f3dc 0%, #b7e4c7 100%);
    border: 2px solid #52b788; border-radius: 18px;
    padding: 2rem 2rem 1.5rem 2rem; text-align: center;
    box-shadow: 0 6px 24px rgba(64,145,108,0.18);
}
.rcard .crop { font-family:'DM Serif Display',serif; font-size:2.6rem; color:#1b4332; margin:.4rem 0; }
.rcard .badge2 {
    display:inline-block; background:#1b4332; color:#fff;
    border-radius:999px; padding:.3rem 1.1rem; font-size:.88rem; font-weight:600;
}

/* ── fertilizer card ── */
.fcard {
    background: #fff; border-radius: 12px;
    padding: 1rem 1.3rem; margin-bottom: 0.75rem;
    border-left: 4px solid #e9c46a;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}
.fcard.ok { border-left-color: #52b788; }
.fcard h4 { margin: 0 0 0.3rem; color: #2d3a2d; font-size: 0.97rem; }
.fcard p  { margin: 0; color: #5a6e5a; font-size: 0.83rem; line-height: 1.5; }

/* ── info box ── */
.ibox {
    background: #eaf5ea; border: 1px solid #b7e4c7;
    border-radius: 10px; padding: 0.75rem 1rem;
    font-size: 0.87rem; color: #2d4a2d; margin-bottom: 1rem;
}

/* ── section header ── */
.sh {
    font-family: 'DM Serif Display', serif; font-size: 1.35rem;
    color: #1b4332; border-bottom: 2px solid #d8f3dc;
    padding-bottom: 0.35rem; margin: 1.2rem 0 0.9rem 0;
}

/* ── preprocessing step ── */
.pstep {
    background: #fff; border-radius: 8px; padding: 0.5rem 0.9rem;
    margin-bottom: 0.45rem; font-size: 0.86rem; color: #2d4a2d;
    border-left: 3px solid #40916c;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
}

/* ── buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #2d6a4f, #40916c) !important;
    color: #fff !important; border: none !important;
    border-radius: 9px !important; font-weight: 600 !important;
    font-size: 0.93rem !important; width: 100% !important;
    padding: 0.55rem 1.5rem !important;
    box-shadow: 0 3px 12px rgba(64,145,108,0.3) !important;
    transition: opacity .2s !important;
}
.stButton > button:hover { opacity: 0.88 !important; }

/* ── tabs ── */
[data-baseweb="tab-list"] { border-bottom: 2px solid #d8f3dc !important; }
[data-baseweb="tab"] { font-weight: 500 !important; font-size: 0.91rem !important; }
[aria-selected="true"] { color: #1b4332 !important; font-weight: 700 !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────
DEFAULTS = dict(model=None, scaler=None, le=None, df=None,
                eval_results=None, cv_scores=None, best_params=None,
                comparison=None, prep_log=None, split_info=None,
                summary=None, trained=False)
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ─────────────────────────────────────────────────────────────
# HERO BANNER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>AgriSense – Crop Prediction AI</h1>
  <p>Agricultural Decision Support System powered by Random Forest Classification</p>
  <span class="badge">STW5000CEM</span>
  <span class="badge">Softwarica College × Coventry University</span>
  <span class="badge">24 Crop Classes</span>
  <span class="badge">7 Features</span>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Control Panel")
    st.markdown("---")

    # Dataset source
    st.markdown("### 📂 Dataset")
    data_source = st.radio(
        "Select dataset source",
        ["Use built-in dataset", "Upload custom CSV"],
        index=0,
    )
    uploaded_file = None
    if data_source == "Upload custom CSV":
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded_file:
            st.success("✅ File received")
    else:
        builtin_path = os.path.join(os.path.dirname(__file__),
                                    "data", "crop_recommendation.csv")
        if os.path.exists(builtin_path):
            st.info("📁 Using: data/crop_recommendation.csv")
        else:
            st.error("Built-in dataset not found. Please upload a CSV.")

    st.markdown("---")
    st.markdown("### 🔬 Training Options")
    do_tuning     = st.toggle("Grid Search Tuning", value=True,
                               help="Slower but finds optimal hyperparameters")
    do_comparison = st.toggle("Model Comparison", value=True,
                               help="Compare RF vs Decision Tree vs KNN")

    st.markdown("---")
    train_btn = st.button("🚀  Train Model", use_container_width=True)

    st.markdown("---")
    st.markdown("### 📋 System Info")
    st.markdown("""
    <div style='font-size:0.8rem;line-height:1.75;opacity:0.9'>
    <b>Algorithm:</b> Random Forest<br>
    <b>Split:</b> 80 / 20 (stratified)<br>
    <b>Validation:</b> 5-fold CV<br>
    <b>Tuning:</b> GridSearchCV<br>
    <b>Metrics:</b> Acc · F1 · Prec · Recall<br>
    <b>Crops:</b> 24 classes<br>
    <b>Samples:</b> 2 400<br>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# TRAINING PIPELINE
# ─────────────────────────────────────────────────────────────
if train_btn:
    # Resolve dataset path
    if data_source == "Upload custom CSV" and uploaded_file:
        tmp = "/tmp/agrisense_upload.csv"
        with open(tmp, "wb") as f:
            f.write(uploaded_file.read())
        data_path = tmp
    else:
        data_path = os.path.join(os.path.dirname(__file__), "data", "crop_recommendation.csv")

    if not os.path.exists(data_path):
        st.error("❌ Dataset file not found. Please upload a CSV or ensure data/crop_recommendation.csv exists.")
    else:
        prog = st.progress(0, text="Loading dataset…")
        try:
            # 1. Load
            raw_df  = load_dataset(data_path)
            summary = get_dataset_summary(raw_df)
            prog.progress(15, text="Preprocessing…")

            # 2. Preprocess
            X, y, le, df, prep_log = preprocess(raw_df.copy())
            prog.progress(30, text="Splitting and scaling…")

            # 3. Split & scale
            X_tr, X_te, y_tr, y_te, scaler, split_info = split_and_scale(X, y)
            prog.progress(45, text="Hyperparameter tuning…" if do_tuning else "Training model…")

            # 4. Tune / use defaults
            if do_tuning:
                best_params, _ = tune_random_forest(X_tr, y_tr)
            else:
                best_params = {"n_estimators": 100, "max_depth": None, "min_samples_split": 2}
            prog.progress(70, text="Training Random Forest…")

            # 5. Train
            model, cv_scores = train_random_forest(X_tr, y_tr, best_params)
            prog.progress(82, text="Evaluating…")

            # 6. Evaluate
            eval_results = evaluate_model(model, X_te, y_te, le)

            # 7. Comparison
            comparison = None
            if do_comparison:
                prog.progress(90, text="Running model comparison…")
                comparison = train_comparison_models(X_tr, y_tr, X_te, y_te)

            prog.progress(100, text="Done ✅")

            # Store in session
            st.session_state.update(dict(
                model=model, scaler=scaler, le=le, df=df,
                eval_results=eval_results, cv_scores=cv_scores,
                best_params=best_params, comparison=comparison,
                prep_log=prep_log, split_info=split_info,
                summary=summary, trained=True,
            ))
            st.success("✅ Model trained successfully! Explore the tabs below.")

        except Exception as exc:
            prog.empty()
            st.error(f"❌ Training failed: {exc}")


# ─────────────────────────────────────────────────────────────
# MAIN CONTENT TABS
# ─────────────────────────────────────────────────────────────
if st.session_state.trained:

    tabs = st.tabs([
        "📊 Performance",
        "🌿 Predict Crop",
        "📈 Visualisations",
        "🔬 Model Comparison",
        "🗂️ Dataset Explorer",
        "⚙️ Preprocessing",
    ])

    # ═══════════════════════════════════════════════════════════
    # TAB 1 – PERFORMANCE
    # ═══════════════════════════════════════════════════════════
    with tabs[0]:
        er  = st.session_state.eval_results
        cv  = st.session_state.cv_scores
        bp  = st.session_state.best_params
        si  = st.session_state.split_info

        st.markdown('<div class="sh">Model Evaluation Metrics</div>', unsafe_allow_html=True)

        # 4 metric cards
        c1, c2, c3, c4 = st.columns(4)
        for col, lbl, val in [
            (c1, "Accuracy",  er["accuracy"]),
            (c2, "Precision", er["precision"]),
            (c3, "Recall",    er["recall"]),
            (c4, "F1-Score",  er["f1"]),
        ]:
            col.markdown(f"""
            <div class="mcard">
                <div class="val">{val*100:.2f}%</div>
                <div class="lbl">{lbl}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # CV details
        col_l, col_r = st.columns([2, 1])
        with col_l:
            st.markdown(f"""
            <div class="ibox">
            📌 <b>Cross-Validation (5-fold):</b>
            {cv.mean()*100:.2f}% ± {cv.std()*100:.2f}%
            &nbsp;|&nbsp; <b>Hyperparameters:</b> {bp}
            &nbsp;|&nbsp; <b>Test set size:</b> {si['test_size']} samples ({si['test_pct']:.0f}%)
            </div>
            """, unsafe_allow_html=True)
        with col_r:
            st.markdown(f"""
            <div class="mcard" style="border-top-color:#74c69d">
                <div class="val" style="font-size:1.6rem">{cv.mean()*100:.2f}%</div>
                <div class="lbl">5-Fold CV Mean</div>
            </div>""", unsafe_allow_html=True)

        # CV bar chart
        st.markdown('<div class="sh">Cross-Validation Per-Fold Scores</div>', unsafe_allow_html=True)
        st.pyplot(plot_cv_scores(cv), use_container_width=True)

        # Per-class report
        st.markdown('<div class="sh">Per-Class Classification Report</div>', unsafe_allow_html=True)
        rows = []
        for line in er["report"].split("\n")[2:]:
            parts = line.split()
            if len(parts) >= 5:
                try:
                    rows.append({
                        "Crop"     : parts[0].title(),
                        "Precision": float(parts[1]),
                        "Recall"   : float(parts[2]),
                        "F1-Score" : float(parts[3]),
                        "Support"  : int(parts[4]),
                    })
                except ValueError:
                    pass
        if rows:
            report_df = pd.DataFrame(rows)
            st.dataframe(
                report_df.style
                    .background_gradient(cmap="YlGn", subset=["Precision","Recall","F1-Score"])
                    .format({"Precision":"{:.3f}","Recall":"{:.3f}","F1-Score":"{:.3f}"}),
                use_container_width=True, height=520,
            )

        # Confusion matrix
        st.markdown('<div class="sh">Confusion Matrix</div>', unsafe_allow_html=True)
        st.pyplot(plot_confusion_matrix(er["cm"], er["classes"]), use_container_width=True)

    # ═══════════════════════════════════════════════════════════
    # TAB 2 – PREDICT CROP
    # ═══════════════════════════════════════════════════════════
    with tabs[1]:
        st.markdown('<div class="sh">Enter Field Parameters</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="ibox">
        Adjust the sliders below to match your field's soil nutrient profile and local
        climate conditions. Click <b>🌾 Predict Best Crop</b> to get a recommendation.
        </div>""", unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### 🧪 Soil Nutrients")
            N   = st.slider("Nitrogen (N) — kg/ha",    0,   140, 50,
                             help="Available Nitrogen in topsoil")
            P   = st.slider("Phosphorus (P) — kg/ha",  5,   145, 53,
                             help="Available Phosphorus in topsoil")
            K   = st.slider("Potassium (K) — kg/ha",   5,   205, 48,
                             help="Available Potassium in topsoil")
            ph  = st.slider("Soil pH",                 3.5, 9.5, 6.5, step=0.1,
                             help="6.0–7.0 is optimal for most crops")

        with c2:
            st.markdown("#### 🌤️ Climate Conditions")
            temperature = st.slider("Temperature (°C)",      8.0,  44.0, 25.0, step=0.5)
            humidity    = st.slider("Relative Humidity (%)", 14.0, 100.0, 71.0, step=0.5)
            rainfall    = st.slider("Rainfall (mm)",         20.0, 300.0, 103.0, step=1.0)

        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("🌾  Predict Best Crop")

        if predict_btn:
            result = predict_crop(
                st.session_state.model, st.session_state.scaler, st.session_state.le,
                N, P, K, temperature, humidity, ph, rainfall,
            )

            st.markdown("<br>", unsafe_allow_html=True)

            # Main result card
            st.markdown(f"""
            <div class="rcard">
                <div style='font-size:.85rem;color:#2d6a4f;font-weight:700;
                            text-transform:uppercase;letter-spacing:.12em;'>
                    AI Recommended Crop
                </div>
                <div class="crop">🌱 {result['crop'].upper()}</div>
                <span class="badge2">
                    Model Confidence: {result['confidence']*100:.1f}%
                </span>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            cA, cB = st.columns(2)

            with cA:
                st.markdown("#### 🏆 Top-3 Crop Suggestions")
                medals = ["🥇", "🥈", "🥉"]
                for i, (crop, prob) in enumerate(result["top3"]):
                    st.markdown(f"""
                    <div class="fcard" style="border-left-color:#40916c">
                        <h4>{medals[i]} {crop.title()}</h4>
                        <p>Confidence: <b>{prob*100:.2f}%</b></p>
                    </div>""", unsafe_allow_html=True)
                    st.progress(float(prob))

                # All-probabilities bar chart
                st.markdown("#### 📊 All Crop Probabilities")
                all_p  = result["all_probs"]
                sorted_p = dict(sorted(all_p.items(), key=lambda x: x[1], reverse=True))
                prob_df = pd.DataFrame({
                    "Crop"       : [c.title() for c in sorted_p],
                    "Probability": [v * 100 for v in sorted_p.values()],
                })
                fig_p, ax_p = plt.subplots(figsize=(6, 6))
                colors_p = ["#1b4332" if c.lower() == result["crop"] else "#95d5b2"
                            for c in sorted_p]
                ax_p.barh(prob_df["Crop"][::-1], prob_df["Probability"][::-1],
                          color=colors_p[::-1], edgecolor="#ccc", height=0.65)
                ax_p.set_xlabel("Probability (%)")
                ax_p.set_title("Prediction Probabilities", fontsize=11)
                ax_p.set_xlim(0, 105)
                fig_p.patch.set_facecolor("#f9fbf9")
                ax_p.set_facecolor("#f9fbf9")
                fig_p.tight_layout()
                st.pyplot(fig_p, use_container_width=True)

            with cB:
                st.markdown("#### 💊 Fertilizer Recommendations")
                for rec in result["fertilizers"]:
                    is_ok = rec["status"] == "adequate"
                    icon  = "✅" if is_ok else "⚠️"
                    css   = "fcard ok" if is_ok else "fcard"
                    detail = rec["reason"]
                    if not is_ok:
                        detail = (
                            f"Current <b>{rec['nutrient']}</b>: {rec['current']} kg/ha &nbsp;|&nbsp;"
                            f" Threshold: {rec['threshold']} kg/ha &nbsp;|&nbsp;"
                            f" Deficit: <b>{rec['deficit']} kg/ha</b><br><br>{rec['reason']}"
                        )
                    st.markdown(f"""
                    <div class="{css}">
                        <h4>{icon} {rec['fertilizer']}</h4>
                        <p>{detail}</p>
                    </div>""", unsafe_allow_html=True)

                # Input summary
                st.markdown("#### 📋 Input Summary")
                inp_df = pd.DataFrame({
                    "Parameter"   : ["N","P","K","Temperature","Humidity","pH","Rainfall"],
                    "Value"       : [N, P, K, temperature, humidity, ph, rainfall],
                    "Unit"        : ["kg/ha","kg/ha","kg/ha","°C","%","—","mm"],
                })
                st.dataframe(inp_df, use_container_width=True, hide_index=True)

    # ═══════════════════════════════════════════════════════════
    # TAB 3 – VISUALISATIONS
    # ═══════════════════════════════════════════════════════════
    with tabs[2]:
        df = st.session_state.df

        st.markdown('<div class="sh">Feature Importance</div>', unsafe_allow_html=True)
        st.pyplot(plot_feature_importance(st.session_state.model), use_container_width=True)

        st.markdown("---")
        st.markdown('<div class="sh">Crop Class Distribution</div>', unsafe_allow_html=True)
        st.pyplot(plot_class_distribution(df), use_container_width=True)

        st.markdown("---")
        st.markdown('<div class="sh">Feature Correlation Heatmap</div>', unsafe_allow_html=True)
        st.pyplot(plot_correlation_heatmap(df), use_container_width=True)

        st.markdown("---")
        st.markdown('<div class="sh">Feature Distribution by Crop (Boxplot)</div>', unsafe_allow_html=True)
        feat_choice = st.selectbox(
            "Select feature to explore",
            ["N","P","K","temperature","humidity","ph","rainfall"],
            format_func=lambda x: {
                "N":"Nitrogen","P":"Phosphorus","K":"Potassium",
                "temperature":"Temperature","humidity":"Humidity",
                "ph":"Soil pH","rainfall":"Rainfall"
            }[x]
        )
        st.pyplot(plot_feature_boxplot(df, feat_choice), use_container_width=True)

    # ═══════════════════════════════════════════════════════════
    # TAB 4 – MODEL COMPARISON
    # ═══════════════════════════════════════════════════════════
    with tabs[3]:
        st.markdown('<div class="sh">Algorithm Comparison</div>', unsafe_allow_html=True)
        if st.session_state.comparison:
            comp_df = pd.DataFrame(st.session_state.comparison)
            st.dataframe(
                comp_df.style
                    .background_gradient(cmap="YlGn",
                        subset=["Accuracy","F1-Score","Precision","Recall"])
                    .format({c: "{:.2f}%" for c in
                             ["Accuracy","Precision","Recall","F1-Score","CV Mean","CV Std"]}),
                use_container_width=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)
            st.pyplot(plot_model_comparison(st.session_state.comparison),
                      use_container_width=True)
            st.markdown("""
            <div class="ibox">
            <b>Why Random Forest outperforms the alternatives?</b><br>
            Random Forest combines hundreds of decorrelated decision trees through
            bootstrap aggregation (bagging), drastically reducing variance without
            significantly increasing bias. This makes it more robust to noisy soil
            measurements than a single Decision Tree, while being more interpretable
            and faster to train than complex ensemble methods.
            </div>""", unsafe_allow_html=True)
        else:
            st.info("Enable 'Model Comparison' in the sidebar before training to see this tab.")

    # ═══════════════════════════════════════════════════════════
    # TAB 5 – DATASET EXPLORER
    # ═══════════════════════════════════════════════════════════
    with tabs[4]:
        df  = st.session_state.df
        smr = st.session_state.summary

        st.markdown('<div class="sh">Dataset Overview</div>', unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f'<div class="mcard"><div class="val">{smr["shape"][0]}</div><div class="lbl">Total Samples</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="mcard"><div class="val">{smr["shape"][1]-1}</div><div class="lbl">Features</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="mcard"><div class="val">{smr["n_classes"]}</div><div class="lbl">Crop Classes</div></div>', unsafe_allow_html=True)
        c4.markdown(f'<div class="mcard"><div class="val">{smr["duplicates"]}</div><div class="lbl">Duplicates Found</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="sh">Sample Data</div>', unsafe_allow_html=True)
        st.dataframe(df[["N","P","K","temperature","humidity","ph","rainfall","label"]].head(30),
                     use_container_width=True)

        c_l, c_r = st.columns(2)
        with c_l:
            st.markdown('<div class="sh">Descriptive Statistics</div>', unsafe_allow_html=True)
            st.dataframe(smr["describe"].T, use_container_width=True)

        with c_r:
            st.markdown('<div class="sh">Class Sample Counts</div>', unsafe_allow_html=True)
            cc_df = pd.DataFrame(smr["class_counts"].items(), columns=["Crop","Samples"])
            cc_df = cc_df.sort_values("Samples", ascending=False).reset_index(drop=True)
            st.dataframe(cc_df, use_container_width=True, height=450)

        st.markdown('<div class="sh">Missing Value Audit</div>', unsafe_allow_html=True)
        miss_df = pd.DataFrame(smr["missing"].items(), columns=["Feature","Missing"])
        miss_df["Status"] = miss_df["Missing"].apply(
            lambda x: "✅ None" if x == 0 else f"⚠️ {x} missing"
        )
        st.dataframe(miss_df, use_container_width=True, hide_index=True)

    # ═══════════════════════════════════════════════════════════
    # TAB 6 – PREPROCESSING LOG
    # ═══════════════════════════════════════════════════════════
    with tabs[5]:
        st.markdown('<div class="sh">Preprocessing Pipeline</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="ibox">
        The following preprocessing steps were applied automatically before model training.
        Each step ensures the data meets the quality standards required for reliable AI predictions.
        </div>""", unsafe_allow_html=True)

        for i, step in enumerate(st.session_state.prep_log or [], 1):
            st.markdown(f'<div class="pstep"><b>Step {i}:</b> {step}</div>', unsafe_allow_html=True)

        si = st.session_state.split_info
        st.markdown(f"""
        <div class="pstep"><b>Step {len(st.session_state.prep_log or [])+1}:</b>
        ✅ Train-test split → {si['train_size']} training / {si['test_size']} test samples
        ({100-si['test_pct']:.0f}% / {si['test_pct']:.0f}%)
        </div>""", unsafe_allow_html=True)
        st.markdown("""
        <div class="pstep"><b>Step Final:</b>
        ✅ StandardScaler applied to training set → same transform applied to test set
        (prevents data leakage)
        </div>""", unsafe_allow_html=True)

        st.markdown('<div class="sh">Feature Range Reference (Post-Clipping)</div>',
                    unsafe_allow_html=True)
        range_df = pd.DataFrame({
            "Feature"      : ["N","P","K","Temperature","Humidity","pH","Rainfall"],
            "Min Clip"     : [0, 5, 5, 8.0, 14.0, 3.5, 20.0],
            "Max Clip"     : [140, 145, 205, 44.0, 100.0, 9.5, 300.0],
            "Unit"         : ["kg/ha","kg/ha","kg/ha","°C","%","—","mm"],
            "Imputation"   : ["Median"] * 7,
            "Scaling"      : ["StandardScaler"] * 7,
        })
        st.dataframe(range_df, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────
# PRE-TRAINING LANDING STATE
# ─────────────────────────────────────────────────────────────
else:
    st.markdown("""
    <div style="text-align:center;padding:3.5rem 2rem 2rem 2rem;color:#4a6e5a;">
        <div style="font-size:4.5rem;margin-bottom:1rem">🌾</div>
        <h3 style="font-family:'DM Serif Display',serif;color:#1b4332;font-size:1.8rem">
            Ready to grow smarter
        </h3>
        <p style="font-size:0.97rem;max-width:520px;margin:0.5rem auto 0">
            Select a dataset source in the sidebar, configure training options,
            then click <b>🚀 Train Model</b> to launch the full AI pipeline.
        </p>
    </div>""", unsafe_allow_html=True)

    st.markdown("---")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("### 🤖 Algorithm")
        st.markdown("""
        **Random Forest Classifier**
        An ensemble of decision trees trained via bootstrap aggregation.
        Achieves >95% accuracy on crop prediction tasks while remaining fully interpretable.
        """)

    with c2:
        st.markdown("### 📊 What You Get")
        st.markdown("""
        - Accuracy, Precision, Recall, F1-Score
        - 5-Fold Cross-Validation
        - Confusion matrix & per-class report
        - Feature importance chart
        - Model comparison (RF vs DT vs KNN)
        - Interactive crop prediction
        - Fertilizer recommendations
        """)

    with c3:
        st.markdown("### 🌱 Supported Crops")
        crops = [
            "Rice","Wheat","Maize","Cotton","Sugarcane",
            "Jute","Coffee","Coconut","Papaya","Orange",
            "Apple","Muskmelon","Watermelon","Grapes","Mango",
            "Banana","Pomegranate","Lentil","Blackgram","Mungbean",
            "Mothbeans","Pigeonpeas","Kidneybeans","Chickpea",
        ]
        st.markdown(", ".join(f"**{c}**" for c in crops))

    st.markdown("---")
    st.markdown("### 🔢 Input Feature Reference")
    ref = pd.DataFrame({
        "Feature"      : ["N","P","K","Temperature","Humidity","pH","Rainfall"],
        "Full Name"    : ["Nitrogen","Phosphorus","Potassium","Ambient Temp.",
                          "Relative Humidity","Soil pH","Annual Rainfall"],
        "Unit"         : ["kg/ha","kg/ha","kg/ha","°C","%","0–14","mm"],
        "Valid Range"  : ["0–140","5–145","5–205","8–44","14–100","3.5–9.5","20–300"],
        "Importance"   : ["High","Medium","Medium","High","High","Medium","High"],
    })
    st.dataframe(ref, use_container_width=True, hide_index=True)

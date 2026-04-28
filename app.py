# ==========================================
# Diabetes Risk Prediction - Professional UI
# ==========================================

import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import base64

# ==============================
# PAGE CONFIG
# ==============================

st.set_page_config(page_title="Diabetes Risk Predictor", layout="centered")

# ==============================
# BACKGROUND + STYLING
# ==============================

def set_background(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', sans-serif;
        }}

        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}

        /* Main Glass Container */
        .block-container {{
            background-color: rgba(255, 255, 255, 0.85);
            backdrop-filter: blur(15px);
            border: 1px solid rgba(255, 255, 255, 0.4);
            padding: 3rem 4rem !important;
            border-radius: 32px;
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.15);
            margin-top: 3rem;
            max-width: 800px !important;
        }}

        /* Medical Theme Typography */
        h1 {{
            color: #0d9488 !important; /* Teal 600 */
            font-weight: 800 !important;
            text-transform: uppercase;
            letter-spacing: 2px;
            margin-bottom: 0.5rem !important;
            text-align: center;
        }}
        
        .pulse-line {{
            height: 3px;
            width: 100px;
            background: linear-gradient(90deg, transparent, #0d9488, transparent);
            margin: 0 auto 2rem auto;
            animation: pulse 2s infinite ease-in-out;
        }}

        @keyframes pulse {{
            0% {{ width: 50px; opacity: 0.5; }}
            50% {{ width: 150px; opacity: 1; }}
            100% {{ width: 50px; opacity: 0.5; }}
        }}

        h3 {{
            color: #334155 !important;
            font-weight: 700 !important;
            border-left: 5px solid #0d9488;
            padding-left: 15px;
            margin: 2rem 0 1rem 0 !important;
        }}

        /* Custom Input Styling */
        .stNumberInput div[data-baseweb="input"] {{
            background-color: rgba(241, 245, 249, 0.7) !important;
            border: 2px solid #e2e8f0 !important;
            border-radius: 16px !important;
            transition: all 0.3s ease;
        }}

        .stNumberInput div[data-baseweb="input"]:focus-within {{
            border-color: #0d9488 !important;
            box-shadow: 0 0 0 4px rgba(13, 148, 136, 0.1) !important;
        }}

        /* Buttons - Medical Action Style */
        .stButton > button {{
            height: 58px !important;
            font-weight: 700 !important;
            border-radius: 16px !important;
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1) !important;
            letter-spacing: 1px !important;
        }}

        /* Primary: Clinical Green/Teal */
        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #0d9488 0%, #0f766e 100%) !important;
            color: white !important;
            border: none !important;
            box-shadow: 0 10px 20px -5px rgba(13, 148, 136, 0.4) !important;
        }}

        .stButton > button[kind="primary"]:hover {{
            transform: translateY(-3px) scale(1.02);
            box-shadow: 0 20px 25px -5px rgba(13, 148, 136, 0.5) !important;
        }}

        /* Secondary: Slate Neutral */
        .stButton > button:not([kind="primary"]) {{
            background-color: #f8fafc !important;
            color: #64748b !important;
            border: 2px solid #e2e8f0 !important;
        }}

        /* Progress Dots (Custom) */
        .step-indicator {{
            display: flex;
            justify-content: center;
            gap: 8px;
            margin-bottom: 2rem;
        }}
        
        .dot {{
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background-color: #cbd5e1;
        }}
        
        .dot.active {{
            background-color: #0d9488;
            transform: scale(1.3);
            box-shadow: 0 0 10px rgba(13, 148, 136, 0.5);
        }}

        </style>
        """,
        unsafe_allow_html=True
    )

# Apply Background
set_background("medical_background_v2.png")

# ==============================
# LOGO + HEADER
# ==============================

with open("Logo.png", "rb") as f:
    logo_data = base64.b64encode(f.read()).decode()

st.markdown(
    f"""
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px;">
        <h1 style="text-align: left; margin: 0 !important;">DiaPlus AI</h1>
        <img src="data:image/png;base64,{logo_data}" style="width: 120px;">
    </div>
    <div class="pulse-line"></div>
    """,
    unsafe_allow_html=True
)

# ==============================
# LOAD DATA + TRAIN MODEL
# ==============================

@st.cache_resource
def get_model():
    data = pd.read_csv("diabetes (1).csv")
    X = data.drop("Outcome", axis=1)
    y = data["Outcome"]
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

model = get_model()

# ==============================
# STEP SYSTEM
# ==============================

if "step" not in st.session_state:
    st.session_state.step = 1

default_values = {
    "preg": 0,
    "glu": 0,
    "bp": 0,
    "skin": 0,
    "ins": 0,
    "bmi": 0.0,
    "dpf": 0.0,
    "age": 0
}

for key, value in default_values.items():
    if key not in st.session_state:
        st.session_state[key] = value

def next_step():
    st.session_state.step += 1

def prev_step():
    st.session_state.step -= 1

# ==============================
# STEP UI
# ==============================

st.markdown("<h3>Enter Your Details</h3>", unsafe_allow_html=True)

# STEP 1
if st.session_state.step == 1:
    st.session_state.preg = st.number_input("Pregnancies", 0)
    st.button("Next ➡", on_click=next_step, type="primary")

# STEP 2
elif st.session_state.step == 2:
    st.session_state.glu = st.number_input("Glucose Level", 0)
    col1, col2 = st.columns(2)
    col1.button("⬅ Previous", on_click=prev_step)
    col2.button("Next ➡", on_click=next_step, type="primary")

# STEP 3
elif st.session_state.step == 3:
    st.session_state.bp = st.number_input("Blood Pressure", 0)
    col1, col2 = st.columns(2)
    col1.button("⬅ Previous", on_click=prev_step)
    col2.button("Next ➡", on_click=next_step, type="primary")

# STEP 4
elif st.session_state.step == 4:
    st.session_state.skin = st.number_input("Skin Thickness", 0)
    col1, col2 = st.columns(2)
    col1.button("⬅ Previous", on_click=prev_step)
    col2.button("Next ➡", on_click=next_step, type="primary")

# STEP 5
elif st.session_state.step == 5:
    st.session_state.ins = st.number_input("Insulin", 0)
    col1, col2 = st.columns(2)
    col1.button("⬅ Previous", on_click=prev_step)
    col2.button("Next ➡", on_click=next_step, type="primary")

# STEP 6
elif st.session_state.step == 6:
    st.session_state.bmi = st.number_input("BMI", 0.0)
    col1, col2 = st.columns(2)
    col1.button("⬅ Previous", on_click=prev_step)
    col2.button("Next ➡", on_click=next_step, type="primary")

# STEP 7
elif st.session_state.step == 7:
    st.session_state.dpf = st.number_input("Diabetes Pedigree Function", 0.0)
    col1, col2 = st.columns(2)
    col1.button("⬅ Previous", on_click=prev_step)
    col2.button("Next ➡", on_click=next_step, type="primary")

# STEP 8
elif st.session_state.step == 8:
    st.session_state.age = st.number_input("Age", 0)
    col1, col2 = st.columns(2)
    col1.button("⬅ Previous", on_click=prev_step)
    col2.button("Predict 🔍", on_click=next_step, type="primary")

# FINAL STEP
elif st.session_state.step == 9:

    features = np.array([[
        st.session_state.preg,
        st.session_state.glu,
        st.session_state.bp,
        st.session_state.skin,
        st.session_state.ins,
        st.session_state.bmi,
        st.session_state.dpf,
        st.session_state.age
    ]])

    prediction = model.predict(features)
    prediction_proba = model.predict_proba(features)[0][1]

    st.markdown("---")
    
    if prediction[0] == 1:
        st.markdown(f"""
            <div class="result-card high-risk">
                <h2 style='color:#991b1b; margin:0;'>⚠️ High Risk Detected</h2>
                <p style='color:#b91c1c; font-size:1.1rem; margin-top:10px;'>
                    Our analysis indicates a high probability ({prediction_proba:.1%}) of diabetes risk. 
                    Please consult a medical professional for a formal diagnosis.
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        st.subheader("📋 Personalized Recommendations")
        tab1, tab2, tab3 = st.tabs(["🛡️ Precautions", "💡 Solutions", "🏥 Medical Aids"])
        
        with tab1:
            st.info("**Immediate Precautions to Take:**")
            st.markdown("""
            *   **Blood Sugar Tracking:** Start a daily log of your glucose levels.
            *   **Dietary Audit:** Identify and eliminate hidden sugars in your diet (sodas, white bread, processed snacks).
            *   **Hydration:** Prioritize water over any flavored or sweetened beverages.
            *   **Foot Check:** Examine your feet daily for any cuts, blisters, or swelling.
            """)
            
        with tab2:
            st.success("**Actionable Solutions:**")
            st.markdown("""
            *   **Medical Consultation:** Schedule an appointment with an endocrinologist or your GP.
            *   **Consistent Activity:** Aim for a 30-minute brisk walk daily. Consistency is key to insulin sensitivity.
            *   **Portion Control:** Use smaller plates to manage calorie intake without feeling deprived.
            *   **Fiber-Rich Diet:** Increase intake of green leafy vegetables, lentils, and whole grains.
            """)
            
        with tab3:
            st.warning("**Recommended Medical Aids:**")
            st.markdown("""
            *   **Digital Glucometer:** For accurate and quick at-home testing.
            *   **HbA1c Test Kit:** To measure your average blood sugar levels over the past 3 months.
            *   **Smart Scale:** To track weight trends and BMI accurately.
            *   **Compression Socks:** To help with circulation if you experience any swelling.
            """)
            
    else:
        st.markdown(f"""
            <div class="result-card low-risk">
                <h2 style='color:#166534; margin:0;'>✅ Low Risk Detected</h2>
                <p style='color:#15803d; font-size:1.1rem; margin-top:10px;'>
                    Great news! Your risk profile is low ({prediction_proba:.1%}). 
                    Maintain your healthy lifestyle to keep it this way.
                </p>
            </div>
        """, unsafe_allow_html=True)

        st.subheader("🌟 Maintenance Guide")
        tab1, tab2, tab3 = st.tabs(["🛡️ Precautions", "💡 Solutions", "🏥 Medical Aids"])

        with tab1:
            st.info("**Stay Vigilant:**")
            st.markdown("""
            *   **Annual Screening:** Continue to get your blood sugar tested once a year.
            *   **Watch for Symptoms:** Be aware of increased thirst, frequent urination, or unexplained fatigue.
            *   **Family History:** Keep track of diabetes prevalence in your immediate family.
            """)
            
        with tab2:
            st.success("**Wellness Solutions:**")
            st.markdown("""
            *   **Preventative Diet:** Stick to a low-glycemic index diet to avoid sugar spikes.
            *   **Strength Training:** Adding muscle helps your body process glucose more efficiently.
            *   **Stress Management:** High stress can raise blood sugar; practice meditation or yoga.
            """)
            
        with tab3:
            st.warning("**Helpful Tools:**")
            st.markdown("""
            *   **Fitness Tracker:** Use a smartwatch to ensure you hit 10,000 steps daily.
            *   **Meal Planning Apps:** To discover new healthy recipes and track nutrients.
            *   **Water Tracking App:** To ensure optimal hydration levels.
            """)

    st.markdown("---")
    if st.button("🔄 Restart Assessment"):
        st.session_state.step = 1
        st.rerun()
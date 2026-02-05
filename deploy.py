import streamlit as st
import joblib
from pathlib import Path

# ---------------------------------
# Page Settings
# ---------------------------------
st.set_page_config(
    page_title="Nepali News Category Detector",
    page_icon="🗞️",
    layout="centered"
)

st.markdown("## 🗞️ Nepali News Category Detector")
st.caption("AI-based classification of Nepali news articles")

# ---------------------------------
# Load Model & Encoder
# ---------------------------------
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "nepali_news_classifier.joblib"
ENCODER_PATH = BASE_DIR / "nepali_news_label_encoder.joblib"

@st.cache_resource(show_spinner=True)
def load_model():
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    return model, encoder

model, encoder = load_model()

# ---------------------------------
# User Input
# ---------------------------------
news_input = st.text_area(
    "✍️ Enter Nepali News Text",
    placeholder="यहाँ नेपाली समाचार टाइप गर्नुहोस्...",
    height=200
)

# ---------------------------------
# Prediction
# ---------------------------------
if st.button("📌 Classify News", use_container_width=True):

    if news_input.strip() == "":
        st.warning("⚠️ कृपया समाचार पाठ प्रविष्ट गर्नुहोस्।")

    else:
        pred_encoded = model.predict([news_input])[0]
        pred_label = encoder.inverse_transform([pred_encoded])[0]

        st.success(f"📂 Predicted Category: **{pred_label}**")

        st.info("This result is generated using a trained machine learning model.")

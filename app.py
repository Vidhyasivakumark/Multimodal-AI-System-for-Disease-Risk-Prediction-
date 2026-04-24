import streamlit as st
import tensorflow as tf
import joblib

from utils.preprocess import (
    preprocess_image,
    preprocess_text,
    preprocess_structured
)

from predict import predict_all


# ================= LOAD MODELS =================
@st.cache_resource
def load_models():

    # Fix keras issue
    from tensorflow.keras.layers import Dense
    _original_dense_init = Dense.__init__

    def patched_dense_init(self, *args, **kwargs):
        kwargs.pop("quantization_config", None)
        _original_dense_init(self, *args, **kwargs)

    Dense.__init__ = patched_dense_init

    cv_model = tf.keras.models.load_model(
        "models/densenet_model_clean.h5",
        compile=False
    )

    nlp_model = joblib.load("models/best_nlp_model.pkl")
    ml_model = joblib.load("models/best_ml_model.pkl")
    tokenizer = joblib.load("models/tfidf_vectorizer.pkl")
    scaler = joblib.load("models/scaler.pkl")

    return cv_model, nlp_model, ml_model, tokenizer, scaler


cv_model, nlp_model, ml_model, tokenizer, scaler = load_models()


# ================= UI =================
st.title("🧠 Multimodal AI Health Prediction System")
st.markdown("Analyze patient data using Image + Text + Medical Inputs")

st.markdown("---")
st.subheader("📥 Input Section")

uploaded_file = st.file_uploader("Upload Chest X-ray Image", type=["jpg", "png", "jpeg"])
text_input = st.text_input("Enter Symptoms (example: fever cough cold)")

st.subheader("🩺 Patient Medical Details")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", 0, 120)
    gender = st.selectbox("Gender", ["Male", "Female"])

with col2:
    fever = st.selectbox("Fever", ["No", "Yes"])
    cough = st.selectbox("Cough", ["No", "Yes"])
    breathlessness = st.selectbox("Breathlessness", ["No", "Yes"])

with col3:
    chest_pain = st.selectbox("Chest Pain", ["No", "Yes"])
    spo2 = st.slider("SpO2 (%)", 50, 100, 98)
    wbc = st.number_input("WBC Count", 0)
    smoking = st.selectbox("Smoking History", ["No", "Yes"])


# ================= PREDICTION =================
if st.button("🚀 Run Prediction"):

    with st.spinner("Analyzing patient data..."):

        gender_val = 1 if gender == "Male" else 0
        fever_val = 1 if fever == "Yes" else 0
        cough_val = 1 if cough == "Yes" else 0
        breathlessness_val = 1 if breathlessness == "Yes" else 0
        chest_pain_val = 1 if chest_pain == "Yes" else 0
        smoking_val = 1 if smoking == "Yes" else 0

        structured_data = [
            age, gender_val, fever_val, cough_val,
            breathlessness_val, chest_pain_val,
            spo2, wbc, smoking_val
        ]

        img_array = preprocess_image(uploaded_file) if uploaded_file else None
        text_array = preprocess_text(text_input, tokenizer) if text_input else None
        structured_array = preprocess_structured(structured_data, scaler)

        results = predict_all(
            cv_model,
            nlp_model,
            ml_model,
            img_array,
            text_array,
            structured_array
        )

    # ================= OUTPUT =================
    st.markdown("---")
    st.subheader("📤 Model Outputs")

    st.write(f"🖼️ Image Score: {results['cv']:.2f}")
    st.write(f"📝 Text Score: {results['nlp']:.2f}")
    st.write(f"📊 Medical Score: {results['ml']:.2f}")

    # ================= FINAL FUSION =================
    st.subheader("🎯 Final Decision")

    w_cv = 0.5
    w_nlp = 0.3
    w_ml = 0.2

    final_score = (w_cv * results["cv"]) + (w_nlp * results["nlp"]) + (w_ml * results["ml"])

    st.write(f"🔥 Final Score: {final_score:.2f}")

    if final_score > 0.5:
        st.success("✅ FINAL RESULT: POSITIVE (High Risk)")
    else:
        st.error("❌ FINAL RESULT: NEGATIVE (Low Risk)")
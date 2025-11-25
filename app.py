import streamlit as st
import joblib

# Load the saved model and vectorizer
@st.cache_resource
def load_model():
    vectorizer = joblib.load('vectorizer.pkl')
    model = joblib.load('model.pkl')
    return vectorizer, model

vectorizer, model = load_model()

st.title("🕵️‍♀️ Fake Job Posting Detector")

st.write("Paste a job posting below (title + description + requirements) and I’ll predict whether it looks real or suspicious.")

# Text input area
user_input = st.text_area("Job posting text", height=250, placeholder="Paste the job title, company profile, description, and requirements here...")

if st.button("Check Job Posting"):
    if not user_input.strip():
        st.warning("Please paste some job text first 🙂")
    else:
        # Transform input using the vectorizer
        X_input = vectorizer.transform([user_input])

        # Predict class
        pred_class = model.predict(X_input)[0]

        # Optionally get probability
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_input)[0][1]  # probability of class 1 (fraud)
        else:
            proba = None

        if pred_class == 1:
            st.error("⚠ This job posting looks **SUSPICIOUS / POSSIBLY FAKE**.")
            if proba is not None:
                st.write(f"Estimated fraud probability: **{proba:.2f}**")
            st.write("Be careful with things like:")
            st.markdown("- Very high salary for low experience")
            st.markdown("- No clear company details")
            st.markdown("- Asking for money / registration fee")
        else:
            st.success("✅ This job posting looks **LIKELY REAL**.")
            if proba is not None:
                st.write(f"Estimated fraud probability: **{proba:.2f}**")
            st.write("Still, always verify the company website and reviews.")

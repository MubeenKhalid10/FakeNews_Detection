# 📰 Fake News Detection Web App using Streamlit

import streamlit as st
import joblib
import re
import string

# Load the trained model and vectorizer
model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Text cleaning function (same as before)
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text.strip()

# Streamlit page configuration
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# Title and description
st.title("📰 Fake News Detection App")
st.write("Paste any news article or headline below to check whether it’s **Real** or **Fake** using a trained Machine Learning model.")

# Input text box
news_input = st.text_area("Enter News Content Here", height=200, placeholder="Type or paste news text...")

# Predict button
if st.button("Check News Authenticity"):
    if news_input.strip() == "":
        st.warning("⚠️ Please enter some text before checking.")
    else:
        cleaned = clean_text(news_input)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]

        if prediction == 1:
            st.error("🚨 The news seems **FAKE**.")
        else:
            st.success("✅ The news seems **REAL**.")

# Footer
st.markdown("---")
st.caption("Created with ❤️ using Streamlit and Machine Learning")

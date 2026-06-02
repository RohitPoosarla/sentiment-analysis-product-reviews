import streamlit as st
import joblib
import re

# Load saved model and vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.strip()
    return text


# App title
st.title("Product Review Sentiment Analysis")

st.write("Enter a product review below and the model will predict whether it is Positive, Negative, or Neutral.")

# User input
review = st.text_area("Enter Product Review")

# Predict button
if st.button("Predict Sentiment"):
    if review.strip() == "":
        st.warning("Please enter a review.")
    else:
        cleaned_review = clean_text(review)
        vectorized_review = vectorizer.transform([cleaned_review])
        prediction = model.predict(vectorized_review)[0]

        st.subheader("Predicted Sentiment:")
        st.success(prediction)
import streamlit as st
import pickle
import numpy as np
import pandas as pd

# --- Load model, scaler, and feature columns ---
with open('movie_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('feature_columns.pkl', 'rb') as f:
    feature_columns = pickle.load(f)

# --- Page config ---
st.set_page_config(page_title="🎬 Movie Rating Predictor", layout="centered")

# --- Header ---
st.markdown("""
    <h1 style='text-align: center; color: #E50914;'>🎬 Movie Rating Predictor</h1>
    <p style='text-align: center; color: grey;'>Will your movie be a hit or a miss?</p>
    <hr>
""", unsafe_allow_html=True)

# --- Input form ---
st.subheader("Enter Movie Details")

col1, col2 = st.columns(2)

with col1:
    year = st.number_input("Release Year", min_value=1900, max_value=2025, value=2020)
    duration = st.number_input("Duration (minutes)", min_value=30, max_value=300, value=120)
    votes = st.number_input("Expected Votes", min_value=0, max_value=3000000, value=50000)

with col2:
    genre = st.selectbox("Primary Genre", [
        'Action', 'Adventure', 'Animation', 'Biography', 'Comedy',
        'Crime', 'Documentary', 'Drama', 'Family', 'Fantasy',
        'Film-Noir', 'History', 'Horror', 'Music', 'Musical',
        'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'Western'
    ])
    certificate = st.selectbox("Certificate", [
        'G', 'PG', 'PG-13', 'R', 'U', 'U/A', 'UA', '12', '15+', '18', 'Unknown'
    ])

# --- Predict button ---
st.markdown("<br>", unsafe_allow_html=True)
predict_btn = st.button("🎬 Predict Rating", use_container_width=True)

if predict_btn:
    # Build input dataframe with all feature columns set to 0
    input_data = pd.DataFrame([np.zeros(len(feature_columns))], columns=feature_columns)

    # Fill in numerical values
    input_data['Year'] = year
    input_data['Duration (min)'] = duration
    input_data['Votes'] = votes

    # Fill in genre (one-hot)
    genre_col = f'Genre_{genre}'
    if genre_col in input_data.columns:
        input_data[genre_col] = 1

    # Fill in certificate (one-hot)
    cert_col = f'Certificate_{certificate}'
    if cert_col in input_data.columns:
        input_data[cert_col] = 1

    # Scale and predict
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]

    # --- Show result ---
    st.markdown("<hr>", unsafe_allow_html=True)
    if prediction == 1:
        st.markdown("""
            <div style='background-color:#1db954; padding:20px; border-radius:10px; text-align:center;'>
                <h2 style='color:white;'>🟢 Good Movie!</h2>
                <p style='color:white;'>This movie is predicted to score 7.0 or above on IMDb</p>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
            <div style='background-color:#E50914; padding:20px; border-radius:10px; text-align:center;'>
                <h2 style='color:white;'>🔴 Bad Movie!</h2>
                <p style='color:white;'>This movie is predicted to score below 7.0 on IMDb</p>
            </div>
        """, unsafe_allow_html=True)

    # Confidence scores
    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Prediction Confidence")
    col1, col2 = st.columns(2)
    col1.metric("🔴 Bad Movie", f"{probability[0]*100:.1f}%")
    col2.metric("🟢 Good Movie", f"{probability[1]*100:.1f}%")

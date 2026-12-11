import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from backend.inference import analyze_audio
from utils.explanation import explain
from utils.visualization import generate_spectrogram
from streamlit_echarts import st_echarts
import tempfile
import pandas as pd


# PAGE CONFIG
st.set_page_config(
    page_title="AI Deepfake Voice Detector",
    page_icon="🎙️",
    layout="wide"
)


# CUSTOM CSS
st.markdown("""
<style>

.main-title {
    text-align:center;
    font-size:50px;
    font-weight:700;
    background:linear-gradient(90deg,#00c6ff,#0072ff);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
}

.result-card{
    padding:20px;
    border-radius:15px;
    background:rgba(255,255,255,0.05);
    border:1px solid rgba(255,255,255,0.1);
}

.real{
    color:#00ff88;
    font-size:30px;
    font-weight:bold;
}

.fake{
    color:#ff4b4b;
    font-size:30px;
    font-weight:bold;
}

</style>
""", unsafe_allow_html=True)


# TITLE
st.markdown(
    '<h1 class="main-title">🎙️ AI Deepfake Voice Detector</h1>',
    unsafe_allow_html=True
)


# LAYOUT
col1, col2 = st.columns([1,1])


# LEFT SIDE (UPLOAD)
with col1:

    st.subheader("Upload Audio")

    uploaded = st.file_uploader(
        "Upload audio file",
        type=["wav","mp3"]
    )

    if uploaded:

        st.audio(uploaded)

        with tempfile.NamedTemporaryFile(delete=False) as tmp:

            tmp.write(uploaded.read())
            path = tmp.name


# RIGHT SIDE (RESULT)
with col2:

    if uploaded and st.button("Analyze"):

        progress = st.progress(0)

        for i in range(100):
            progress.progress(i + 1)

        label, final_score, a_score, s_score = analyze_audio(path)

        progress.empty()


        # RESULT CARD
        st.markdown("### Result")

        if label == "REAL":
            st.markdown('<p class="real">REAL VOICE</p>', unsafe_allow_html=True)
        else:
            st.markdown('<p class="fake">FAKE VOICE</p>', unsafe_allow_html=True)

        st.write("Confidence:", round(final_score,3))


        # CONFIDENCE GAUGE
        gauge_option = {
            "series":[
                {
                    "type":"gauge",
                    "min":0,
                    "max":1,
                    "progress":{"show":True},
                    "detail":{"formatter":"{value}"},
                    "data":[{"value":final_score,"name":"Confidence"}],
                }
            ]
        }

        st_echarts(options=gauge_option, height="300px")


        # MODEL COMPARISON GRAPH
        st.subheader("Model Scores")

        df = pd.DataFrame({
            "Model":["AASIST","SSL"],
            "Score":[a_score,s_score]
        })

        st.bar_chart(df.set_index("Model"))


        # REASONS
        st.subheader("AI Explanation")

        reasons = explain(a_score, s_score)

        for r in reasons:
            st.write("-", r)


        # SPECTROGRAM
        st.subheader("Audio Spectrogram")

        fig = generate_spectrogram(path)

        st.pyplot(fig)
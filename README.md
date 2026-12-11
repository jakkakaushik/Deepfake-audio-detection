# 🎙️ Deepfake Audio Detection

### AI-Powered Synthetic Speech Detection Using Deep Learning

An AI-powered deepfake audio detection system that classifies speech recordings as **REAL or FAKE** using an AASIST-based deep-learning architecture.

The system analyses audio signals to identify discriminative temporal and spectral patterns associated with genuine and synthetically generated speech. It processes 16 kHz mono audio recordings and provides predictions through an interactive Streamlit interface.

The model achieved **98% accuracy on the evaluated dataset**.

---

## ✨ Key Features

- **Deepfake Audio Classification:** Classifies audio recordings into REAL or FAKE categories.
- **AASIST-Based Architecture:** Uses an advanced deep-learning architecture designed for audio anti-spoofing.
- **Audio Signal Processing:** Processes 16 kHz mono audio recordings.
- **Temporal and Spectral Analysis:** Learns discriminative patterns associated with synthetic and manipulated speech.
- **Prediction Confidence:** Displays model prediction scores alongside classification results.
- **Audio Spectrogram Visualization:** Generates spectrograms to support visual inspection of audio characteristics.
- **Interactive Web Interface:** Provides a Streamlit application for uploading and analysing audio files.
- **Multiple Audio Formats:** Supports WAV and MP3 uploads.

## 📊 Model Performance

| Metric | Result |
|---|---|
| Evaluated Accuracy | 98% |
| Audio Sampling Rate | 16 kHz |
| Audio Channels | Mono |
| Architecture | AASIST-based |
| Task | Binary Classification |
| Output Classes | REAL / FAKE |

*Accuracy represents the result obtained on the evaluated dataset. Performance may vary across datasets, recording conditions and unseen audio-generation methods.*

## 🧠 Model Architecture

The project uses an AASIST-based deep-learning architecture.

AASIST (Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks) is designed to capture complementary spectral and temporal characteristics of audio signals.

### Processing

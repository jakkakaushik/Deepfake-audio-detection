import librosa
import librosa.display
import matplotlib.pyplot as plt

def generate_spectrogram(audio_path):

    audio, sr = librosa.load(audio_path, sr=16000)

    spec = librosa.amplitude_to_db(
        abs(librosa.stft(audio))
    )

    fig, ax = plt.subplots()

    librosa.display.specshow(spec, sr=sr, x_axis="time", y_axis="hz")

    return fig
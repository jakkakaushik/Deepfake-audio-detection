import librosa
import numpy as np
import torch


def load_audio(path):
    # 1. Load the audio at the correct sample rate
    audio, sr = librosa.load(path, sr=16000, mono=True)

    # 2. DO NOT NORMALIZE! We need the raw energy levels intact.

    # 3. Enforce the strict 64,600 sample limit expected by the AASIST model
    target_length = 64600

    if len(audio) < target_length:
        # Pad with zeros if it's too short
        audio = np.pad(audio, (0, target_length - len(audio)), 'constant')
    elif len(audio) > target_length:
        # Truncate if it's too long
        audio = audio[:target_length]

    # Convert to tensor and add batch dimension
    audio = torch.tensor(audio).float().unsqueeze(0)

    return audio
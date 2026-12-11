import torch
import os
import time
import torch.nn.functional as F
from utils.audio_processing import load_audio
from model.AASIST import Model
from model.ssl_model import SSLDetector
from model.ensemble import ensemble_prediction

# ── Centralized logger ─────────────────────────────────────────────────────────
from utils.logger import get_logger, log_stage_start, log_stage_end, log_stage_error, log_prediction

logger = get_logger(__name__)

# ── Device & paths ─────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "pretrained_aasist.pth")

d_args = {
    "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]],
    "gat_dims": [64, 32],
    "pool_ratios": [0.5, 0.7, 0.5],
    "temperatures": [2.0, 2.0, 100.0],
    "first_conv": 251,
}

logger.info(f"Loading AASIST model from: {MODEL_PATH}")
model = Model(d_args)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()
logger.info("AASIST model loaded successfully.")

ssl_detector = SSLDetector()
logger.warning(
    "SSLDetector loaded but its classification head is untrained. "
    "ssl_score will be ~0.5 and is excluded from the final decision."
)

FAKE_CLASS_IDX = 0
FAKE_THRESHOLD = 0.60
REAL_THRESHOLD = 0.40


def predict(audio_path: str):
    file_name = os.path.basename(audio_path)
    log_stage_start(logger, "aasist_inference", file_name)
    t0 = time.time()
    try:
        audio = load_audio(audio_path).to(device)
        with torch.no_grad():
            _, logits = model(audio)
        probabilities = F.softmax(logits, dim=1)
        score = probabilities[0, FAKE_CLASS_IDX].item()
        logger.debug(f"  raw logits : {logits.cpu().tolist()}")
        logger.debug(f"  probs      : {probabilities.cpu().tolist()}")
        logger.info(f"  AASIST fake score: {score:.4f}")
        label = "FAKE" if score > FAKE_THRESHOLD else ("REAL" if score < REAL_THRESHOLD else "UNCERTAIN")
        logger.info(f"  → label: {label}")
        log_stage_end(logger, "aasist_inference", (time.time() - t0) * 1000)
        return label, score
    except Exception as e:
        log_stage_error(logger, "aasist_inference", e)
        raise


def analyze_audio(audio_path: str):
    file_name = os.path.basename(audio_path)
    log_stage_start(logger, "analyze_audio", file_name)
    t0 = time.time()
    try:
        _, aasist_score = predict(audio_path)
        audio_tensor = load_audio(audio_path).to(device)
        ssl_score = ssl_detector.predict(audio_tensor)
        logger.info(f"  SSL score (untrained): {ssl_score:.4f}")
        final_score = aasist_score
        final_label = "FAKE" if final_score > FAKE_THRESHOLD else "REAL"
        log_prediction(logger, file_name, final_label, final_score, aasist_score, ssl_score)
        log_stage_end(logger, "analyze_audio", (time.time() - t0) * 1000)
        return final_label, final_score, aasist_score, ssl_score
    except Exception as e:
        log_stage_error(logger, "analyze_audio", e)
        raise
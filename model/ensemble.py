import logging

logger = logging.getLogger("deepfake_detector.ensemble")

# Must match the thresholds in inference.py
FAKE_THRESHOLD = 0.60
REAL_THRESHOLD = 0.40


def ensemble_prediction(aasist_score: float, ssl_score: float):
    """
    Weighted ensemble of AASIST and SSL scores.

    ⚠️  Only call this function once SSLDetector is trained.
        Until then, ssl_score ≈ 0.5 and using it will degrade accuracy.

    Parameters
    ----------
    aasist_score : float  P(FAKE) from AASIST          (0–1)
    ssl_score    : float  P(FAKE) from SSLDetector      (0–1)

    Returns
    -------
    label        : str    "FAKE" | "REAL" | "UNCERTAIN"
    final_score  : float  blended fake probability
    """
    final_score = (0.6 * aasist_score) + (0.4 * ssl_score)

    logger.info(
        f"Ensemble: aasist={aasist_score:.4f}, ssl={ssl_score:.4f} "
        f"→ blended={final_score:.4f}"
    )

    if final_score > FAKE_THRESHOLD:
        label = "FAKE"
    elif final_score < REAL_THRESHOLD:
        label = "REAL"
    else:
        label = "UNCERTAIN"

    return label, final_score
import logging

logger = logging.getLogger("deepfake_detector.explanation")

# Must stay in sync with inference.py thresholds
FAKE_THRESHOLD = 0.60
REAL_THRESHOLD = 0.40


def explain(aasist_score: float, ssl_score: float) -> list[str]:
    """
    Human-readable explanation of the detection result.

    Parameters
    ----------
    aasist_score : float  P(FAKE) from AASIST     (0–1)
    ssl_score    : float  P(FAKE) from SSL model   (0–1, unreliable until trained)

    Returns
    -------
    List of plain-English reason strings.
    """
    reasons = []

    if aasist_score > FAKE_THRESHOLD:
        reasons.append(
            f"AASIST detected spectral artifacts typical of AI-generated speech "
            f"(score: {aasist_score:.2f})"
        )
    elif aasist_score < REAL_THRESHOLD:
        reasons.append(
            f"AASIST found no significant artifacts — audio matches natural speech "
            f"(score: {aasist_score:.2f})"
        )
    else:
        reasons.append(
            f"AASIST score is inconclusive (score: {aasist_score:.2f})"
        )

    # Only include SSL explanation if the model has been trained
    # (ssl_score far from 0.5 indicates training has occurred)
    ssl_trained = abs(ssl_score - 0.5) > 0.15
    if ssl_trained:
        if ssl_score > FAKE_THRESHOLD:
            reasons.append(
                f"SSL embeddings are inconsistent with a natural human voice "
                f"(score: {ssl_score:.2f})"
            )
        elif ssl_score < REAL_THRESHOLD:
            reasons.append(
                f"SSL embeddings are consistent with natural human speech "
                f"(score: {ssl_score:.2f})"
            )
    else:
        reasons.append(
            "SSL model is not yet trained — SSL evidence excluded from analysis."
        )

    logger.debug(f"Explanation reasons: {reasons}")
    return reasons
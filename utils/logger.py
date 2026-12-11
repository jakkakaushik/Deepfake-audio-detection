"""
utils/logger.py
───────────────
Centralized logging for the AI Deepfake Voice Detector.

Usage (in any module):
    from utils.logger import get_logger
    logger = get_logger(__name__)

Log file: logs/detector.log   (created automatically)
"""

import logging
import os
from logging.handlers import RotatingFileHandler

# ── Constants ──────────────────────────────────────────────────────────────────
ROOT_LOGGER_NAME = "deepfake_detector"
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
LOG_FILE = os.path.join(LOG_DIR, "detector.log")
LOG_FORMAT = "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
MAX_BYTES = 5 * 1024 * 1024   # 5 MB per file
BACKUP_COUNT = 3               # keep detector.log, detector.log.1, .log.2, .log.3


def _build_root_logger() -> logging.Logger:
    """
    Build and return the root 'deepfake_detector' logger.
    Called once at import time; subsequent calls return the cached logger.
    """
    logger = logging.getLogger(ROOT_LOGGER_NAME)

    # Guard: don't add handlers if already configured
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)   # capture everything; handlers filter below

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    # ── Console handler (INFO and above) ──────────────────────────────────────
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(formatter)
    logger.addHandler(console)

    # ── File handler (DEBUG and above, rotating) ──────────────────────────────
    os.makedirs(LOG_DIR, exist_ok=True)
    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=MAX_BYTES,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.info("Logger initialised — writing to %s", LOG_FILE)
    return logger


# Initialise once on import
_root_logger = _build_root_logger()


def get_logger(name: str) -> logging.Logger:
    """
    Return a child logger under the 'deepfake_detector' hierarchy.

    Parameters
    ----------
    name : str
        Typically pass __name__ so the logger is named after the module,
        e.g. 'deepfake_detector.inference', 'deepfake_detector.utils.audio_processing'.

    Returns
    -------
    logging.Logger
    """
    # Strip package prefix so names stay tidy in log output
    if name.startswith("deepfake_detector."):
        child_name = name
    else:
        # e.g.  __name__ == 'backend.inference'  →  'deepfake_detector.inference'
        leaf = name.split(".")[-1]
        child_name = f"{ROOT_LOGGER_NAME}.{leaf}"

    return logging.getLogger(child_name)


# ── Stage-aware log helpers ────────────────────────────────────────────────────

def log_stage_start(logger: logging.Logger, stage: str, file_name: str = "") -> None:
    """Log the beginning of a pipeline stage."""
    logger.info("▶ STAGE START  [%s]%s", stage, f"  file={file_name}" if file_name else "")


def log_stage_end(logger: logging.Logger, stage: str, duration_ms: float = 0.0) -> None:
    """Log the successful completion of a pipeline stage."""
    logger.info("✔ STAGE END    [%s]  duration=%.1f ms", stage, duration_ms)


def log_stage_error(logger: logging.Logger, stage: str, error: Exception) -> None:
    """Log an unhandled exception inside a pipeline stage."""
    logger.error("✘ STAGE ERROR  [%s]  %s: %s", stage, type(error).__name__, error, exc_info=True)


def log_prediction(
    logger: logging.Logger,
    file_name: str,
    label: str,
    final_score: float,
    aasist_score: float,
    ssl_score: float,
) -> None:
    """Log the final prediction in a structured, easy-to-grep format."""
    logger.info(
        "PREDICTION  file=%-30s  label=%-10s  final=%.4f  aasist=%.4f  ssl=%.4f",
        file_name, label, final_score, aasist_score, ssl_score,
    )
    if label == "REAL" and final_score < 0.05:
        logger.warning(
            "CONFIDENCE TOO LOW  score=%.6f — prediction may be unreliable. "
            "Check for NaN in features or model input.",
            final_score,
        )
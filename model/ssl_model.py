import logging
import torch
from transformers import Wav2Vec2Model

logger = logging.getLogger("deepfake_detector.ssl")


class SSLDetector:
    """
    Wav2Vec2-based deepfake detector.

    ⚠️  STATUS: The linear classification head (`self.classifier`) is
    randomly initialised and has NOT been fine-tuned on any deepfake dataset.
    Until it is trained, `predict()` will return a score of approximately 0.5
    for every input — i.e., pure noise.

    Do NOT include ssl_score in any ensemble until training is complete.

    To train the head:
        1. Freeze `self.model` (Wav2Vec2) weights.
        2. Run a binary cross-entropy training loop over your labelled data
           using only `self.classifier`.
        3. Save the trained head with torch.save(self.classifier.state_dict(), ...)
        4. Re-enable ensemble_prediction() in inference.py.
    """

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        logger.info("Loading Wav2Vec2 base model …")
        self.model = Wav2Vec2Model.from_pretrained(
            "facebook/wav2vec2-base"
        ).to(self.device)
        self.model.eval()

        # Linear classifier head — randomly initialised, NOT YET TRAINED
        self.classifier = torch.nn.Linear(768, 1).to(self.device)
        logger.warning(
            "SSLDetector.classifier is randomly initialised. "
            "ssl_score ≈ 0.5 until training is complete."
        )

    def predict(self, audio_tensor: torch.Tensor) -> float:
        """
        Returns a fake-probability score in [0, 1].
        Score is meaningless (~0.5) until the classifier head is trained.
        """
        with torch.no_grad():
            features = self.model(audio_tensor).last_hidden_state  # (1, T, 768)
            pooled = features.mean(dim=1)                           # (1, 768)
            score = torch.sigmoid(self.classifier(pooled)).item()

        logger.debug(f"SSL raw score: {score:.4f}")
        return score
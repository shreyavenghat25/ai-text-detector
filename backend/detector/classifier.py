import os
import joblib
from .features import stylometry_features, features_to_vector

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "classifier.pkl")


def calibrate(raw_prob: float) -> float:
    """
    The trained classifier produces conservative scores (mostly 0-0.5 range).
    We rescale so its dynamic range covers 0-1, which makes its signal usable
    in the ensemble. Sigmoid centered at the model's empirical midpoint (~0.25).
    """
    import math
    midpoint = 0.25
    steepness = 12.0
    return 1.0 / (1.0 + math.exp(-steepness * (raw_prob - midpoint)))


class StyleClassifier:
    def __init__(self, model_path: str = MODEL_PATH):
        self.model_path = os.path.abspath(model_path)
        self.model = None
        if os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)

    def predict(self, text: str) -> dict:
        feats = stylometry_features(text)
        if self.model is None:
            return {"ai_prob": 0.5, "model_loaded": False}

        x = features_to_vector(feats)
        proba = self.model.predict_proba(x)[0]
        raw_ai_prob = float(proba[1])
        calibrated = calibrate(raw_ai_prob)
        return {
            "ai_prob": calibrated,
            "raw_ai_prob": raw_ai_prob,
            "model_loaded": True,
        }


_clf = None


def get_classifier() -> StyleClassifier:
    global _clf
    if _clf is None:
        _clf = StyleClassifier()
    return _clf
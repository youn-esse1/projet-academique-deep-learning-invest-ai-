"""Prediction agent using an already-trained, frozen GRU checkpoint."""
from src.ml.predict import load_checkpoint, predict_period


class PredictionAgent:
    def __init__(self, checkpoint_path):
        self.model, self.checkpoint = load_checkpoint(checkpoint_path)

    def forecast_period(self, raw_df, start, end):
        return predict_period(raw_df, self.model, self.checkpoint, start, end)

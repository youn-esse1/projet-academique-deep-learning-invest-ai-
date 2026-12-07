
# ============================================================
# INVEST AI V4 - TCN PREDICTION AGENT
# ============================================================

# 1. IMPORTS

from pathlib import Path

import numpy as np
import torch

from src.ml.train_tcn_v4 import TCNMultiHorizon


# ============================================================
# 2. PREDICTION AGENT
# ============================================================

class TCNV4PredictionAgent:

    def __init__(
        self,
        model_path="models/tcn_intraday_v4.pt"
    ):

        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        self.device = torch.device("cpu")

        # Load our trained model
        checkpoint = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=True
        )

        self.window_size = int(
            checkpoint["window_size"]
        )

        self.input_size = int(
            checkpoint["input_size"]
        )

        self.horizons = checkpoint["horizons_bars"]

        self.feature_names = checkpoint[
            "feature_names"
        ]

        self.feature_mean = np.asarray(
            checkpoint["feature_mean"],
            dtype=np.float32
        )

        self.feature_std = np.asarray(
            checkpoint["feature_std"],
            dtype=np.float32
        )

        self.class_names = (
            "SELL", "HOLD", "BUY"
        )

        # Reconstruct the TCN architecture
        self.model = TCNMultiHorizon(
            input_size=self.input_size,
            hidden_size=checkpoint["hidden_size"],
            n_horizons=len(self.horizons)
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        print("TCN V4 Prediction Agent loaded")


    # ========================================================
    # 3. RUN MODEL PREDICTION
    # ========================================================

    def predict(self, window):

        """
        window: normalized data with shape (24, 12)

        Returns probabilities for:
        15 minutes, 30 minutes, 60 minutes.
        """

        window = np.asarray(
            window,
            dtype=np.float32
        )

        expected_shape = (
            self.window_size,
            self.input_size
        )

        if window.shape != expected_shape:
            raise ValueError(
                f"Expected {expected_shape}, "
                f"got {window.shape}"
            )

        if not np.isfinite(window).all():
            raise ValueError(
                "Window contains invalid values"
            )

        # Add batch dimension
        # (24, 12) -> (1, 24, 12)
        tensor = torch.from_numpy(
            window
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():

            logits = self.model(tensor)

            probabilities = torch.softmax(
                logits, dim=-1
            )

        probabilities = (
            probabilities.squeeze(0)
            .cpu()
            .numpy()
        )

        results = {}

        for index, horizon in enumerate(
            self.horizons
        ):

            minutes = int(horizon) * 5

            probs = probabilities[index]

            predicted_class = int(
                np.argmax(probs)
            )

            results[f"{minutes}m"] = {
                "signal": self.class_names[
                    predicted_class
                ],

                "predicted_class": predicted_class,

                "probabilities": {
                    name: float(probs[i])
                    for i, name in enumerate(
                        self.class_names
                    )
                }
            }

        return {
            "agent": "TCN V4 Prediction Agent",
            "model": "TCN Multi-Horizon",
            "horizons": results
        }


    # ========================================================
    # 4. PREDICTION FROM RAW FEATURES
    # ========================================================

    def predict_raw(self, raw_window):

        """
        Receives 24 rows of raw engineered features,
        in exactly the training feature order.
        Applies the training normalization.
        """

        raw_window = np.asarray(
            raw_window,
            dtype=np.float32
        )

        if raw_window.shape != (
            self.window_size,
            self.input_size
        ):
            raise ValueError(
                "Invalid raw feature window shape"
            )

        normalized = (
            raw_window - self.feature_mean
        ) / self.feature_std

        return self.predict(normalized)

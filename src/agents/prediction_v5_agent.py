
import json
import hashlib

from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import torch

from src.ml.models_v5 import TCNV5, GRUV5


class PredictionUnavailable(ValueError):
    """Prediction cannot safely be generated."""
    pass


# 1. Market calendar

@lru_cache(maxsize=512)
def get_market_hours(session):

    calendar = mcal.get_calendar("NASDAQ")

    schedule = calendar.schedule(
        start_date=(
            pd.Timestamp(session)
            - pd.Timedelta(days=14)
        ).date(),
        end_date=session
    )

    if (
        len(schedule) < 2
        or schedule.index[-1].date() != session
    ):
        raise PredictionUnavailable(
            "Invalid trading session"
        )

    return (
        schedule.iloc[-1]["market_open"],
        schedule.iloc[-1]["market_close"],
        schedule.index[-2].date()
    )


# 2. Prediction Agent

class PredictionV5Agent:

    ARCHITECTURES = {
        "TCN": TCNV5,
        "GRU": GRUV5
    }

    def __init__(self, model_dir, device=None):

        self.model_dir = Path(model_dir)

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available()
                else "cpu"
            )
        )

        # Load frozen configuration

        self.manifest = json.loads(
            (self.model_dir / "manifest.json").read_text()
        )

        if self.manifest["ticker"] != "INTC":
            raise ValueError("Unexpected ticker")

        if self.manifest["version"] != "V5":
            raise ValueError("Unexpected model version")

        self.feature_names = self.manifest[
            "feature_names"
        ]

        self.horizons = self.manifest["horizons"]

        self.required_window = self.manifest[
            "required_window"
        ]

        self.weights = self.manifest[
            "ensemble_weights"
        ]

        if self.weights != {"TCN": 0.5, "GRU": 0.5}:
            raise ValueError("Unexpected ensemble weights")

        if self.horizons != [15, 30, 60]:
            raise ValueError("Unexpected horizons")

        if any(
            config["method"] != "identity"
            for config in self.manifest[
                "calibrators"
            ].values()
        ):
            raise ValueError("Unexpected calibration")

        self.models = {}

        for name in self.ARCHITECTURES:

            self.models[name] = self.load_model(name)

        if self.required_window != max(
            config["window"]
            for config in self.models.values()
        ):
            raise ValueError("Inconsistent window sizes")

    # 3. Load and verify checkpoints

    def load_model(self, name):

        config = self.manifest["models"][name]

        path = self.model_dir / config["checkpoint"]

        with path.open("rb") as file:

            checksum = hashlib.file_digest(
                file, "sha256"
            ).hexdigest()

        if checksum != config["sha256"]:
            raise ValueError(
                f"{name}: checkpoint integrity failure"
            )

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        if checkpoint["architecture"] != name:
            raise ValueError("Architecture mismatch")

        if checkpoint["feature_names"] != self.feature_names:
            raise ValueError("Feature mismatch")

        if checkpoint["horizons"] != self.horizons:
            raise ValueError("Horizon mismatch")

        if checkpoint["window_size"] != config["window_size"]:
            raise ValueError("Window mismatch")

        if checkpoint["return_output_scale"] != 100.0:
            raise ValueError("Return scale mismatch")

        model = self.ARCHITECTURES[name](
            **checkpoint["model_params"]
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        model = model.to(self.device)

        model.eval()

        mean = checkpoint["scaler_mean"].numpy()

        std = checkpoint["scaler_std"].numpy()

        expected_shape = (len(self.feature_names),)

        if (
            mean.shape != expected_shape
            or std.shape != expected_shape
            or not np.isfinite(mean).all()
            or not np.isfinite(std).all()
            or not (std > 0).all()
        ):
            raise ValueError("Invalid scaler")

        print(f"{name}: loaded and verified")

        return {
            "model": model,
            "window": checkpoint["window_size"],
            "mean": mean,
            "std": std
        }

    # 4. Extract causal feature history

    def prepare_history(self, features, signal_time):

        signal = pd.Timestamp(signal_time)

        if pd.isna(signal) or signal.tzinfo is None:
            raise PredictionUnavailable(
                "Signal timestamp must be timezone-aware"
            )

        signal = signal.tz_convert("UTC")

        session = signal.tz_convert(
            "America/New_York"
        ).date()

        market_open, market_close, previous_session = (
            get_market_hours(session)
        )

        # Only predict within the trained decision universe

        if (
            signal < market_open + pd.Timedelta(minutes=5)
            or signal + pd.Timedelta(minutes=60) > market_close
            or (signal - market_open) % pd.Timedelta(minutes=5)
            != pd.Timedelta(0)
        ):
            raise PredictionUnavailable(
                "Signal outside admissible market hours"
            )

        required_columns = {
            "bar_end",
            "session",
            "daily_source_date",
            "features_ready",
            *self.feature_names
        }

        missing = required_columns - set(features.columns)

        if missing:
            raise PredictionUnavailable(
                f"Missing columns: {sorted(missing)}"
            )

        frame = features.copy().reset_index(drop=True)

        frame["bar_end"] = pd.to_datetime(
            frame["bar_end"],
            utc=True
        )

        # Ignore all future observations

        frame = frame.loc[
            frame["bar_end"] <= signal
        ].sort_values("bar_end")

        history = frame.tail(
            self.required_window
        ).copy()

        if len(history) != self.required_window:
            raise PredictionUnavailable(
                "Insufficient history"
            )

        # Verify exact contiguous five-minute history

        expected_times = pd.date_range(
            end=signal,
            periods=self.required_window,
            freq="5min"
        )

        actual_times = pd.DatetimeIndex(
            history["bar_end"]
        )

        if not actual_times.equals(expected_times):
            raise PredictionUnavailable(
                "Missing, duplicate or stale market bars"
            )

        if actual_times[0] < market_open + pd.Timedelta(minutes=5):
            raise PredictionUnavailable(
                "History crosses market opening"
            )

        sessions = pd.to_datetime(
            history["session"]
        ).dt.date

        if not (sessions == session).all():
            raise PredictionUnavailable(
                "History crosses trading sessions"
            )

        ready = history["features_ready"]

        if ready.isna().any() or not ready.eq(True).all():
            raise PredictionUnavailable(
                "Features are not ready"
            )

        daily_dates = pd.to_datetime(
            history["daily_source_date"]
        ).dt.date

        if not (daily_dates == previous_session).all():
            raise PredictionUnavailable(
                "Invalid or stale daily context"
            )

        X = history[
            self.feature_names
        ].to_numpy(dtype=np.float32)

        if not np.isfinite(X).all():
            raise PredictionUnavailable(
                "Non-finite input features"
            )

        return X, signal, session

    # 5. Individual model inference

    @torch.inference_mode()
    def predict_model(self, name, history):

        config = self.models[name]

        window = config["window"]

        X = history[-window:]

        # Use the frozen training scaler

        X = (
            X - config["mean"]
        ) / config["std"]

        if not np.isfinite(X).all():
            raise PredictionUnavailable(
                "Non-finite normalized features"
            )

        tensor = torch.from_numpy(
            X[np.newaxis, :, :]
        ).float().to(self.device)

        returns, logits = config["model"](tensor)

        returns = (
            returns[0].cpu().numpy() / 100.0
        )

        probabilities = (
            torch.sigmoid(logits[0]).cpu().numpy()
        )

        if (
            not np.isfinite(returns).all()
            or not np.isfinite(probabilities).all()
        ):
            raise PredictionUnavailable(
                "Non-finite model predictions"
            )

        return returns, probabilities

    # 6. Ensemble inference

    def predict(self, features, signal_time):

        history, signal, session = (
            self.prepare_history(
                features,
                signal_time
            )
        )

        tcn_returns, tcn_probabilities = (
            self.predict_model("TCN", history)
        )

        gru_returns, gru_probabilities = (
            self.predict_model("GRU", history)
        )

        returns = (
            self.weights["TCN"] * tcn_returns
            + self.weights["GRU"] * gru_returns
        )

        probabilities = (
            self.weights["TCN"] * tcn_probabilities
            + self.weights["GRU"] * gru_probabilities
        )

        predictions = {}

        for i, horizon in enumerate(self.horizons):

            predictions[str(horizon)] = {

                "predicted_net_return": float(
                    returns[i]
                ),

                "profit_probability": float(
                    probabilities[i]
                ),

                "models": {

                    "TCN": {
                        "net_return": float(tcn_returns[i]),
                        "probability": float(
                            tcn_probabilities[i]
                        )
                    },

                    "GRU": {
                        "net_return": float(gru_returns[i]),
                        "probability": float(
                            gru_probabilities[i]
                        )
                    }
                }
            }

        return {
            "ticker": "INTC",
            "model_version": "V5",
            "model_run_id": self.model_dir.name,
            "signal_time": signal.isoformat(),
            "session": session.isoformat(),
            "predictions": predictions
        }

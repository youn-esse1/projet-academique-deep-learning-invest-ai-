
import json
import math

from pathlib import Path

import pandas as pd

from src.agents.trading_policy_v5 import (
    ACTIVE, CASH, DELAYED, RANKED, RANKED_THRESHOLD, RANKED_HORIZON,
    resolve_policy, is_active_signal, is_delayed_signal, is_ranked_signal
)


class StrategyV5Agent:

    HORIZONS = [15, 30, 60]

    def __init__(self, model_dir, mode="official", policy=None):

        if mode not in ["official", "demo"]:
            raise ValueError("Invalid strategy mode")

        self.mode = mode
        self.policy = resolve_policy(mode, policy)

        self.model_dir = Path(model_dir)

        self.manifest = json.loads(
            (self.model_dir / "manifest.json").read_text()
        )

        if self.manifest["ticker"] != "INTC":
            raise ValueError("Unexpected ticker")

        if self.manifest["version"] != "V5":
            raise ValueError("Unexpected version")

        if self.manifest["strategy"] != "cash":
            raise ValueError("Frozen policy mismatch")

        self.model_run_id = self.model_dir.name

        # Demonstration parameters only

        self.probability_threshold = 0.40
        self.minimum_return = 0.0

    # 1. Validate prediction metadata

    def validate_prediction(self, prediction, signal):

        if not isinstance(prediction, dict):
            raise ValueError("Invalid prediction")

        if prediction["ticker"] != "INTC":
            raise ValueError("Ticker mismatch")

        if prediction["model_version"] != "V5":
            raise ValueError("Model version mismatch")

        if prediction["model_run_id"] != self.model_run_id:
            raise ValueError("Model run mismatch")

        timestamp = pd.Timestamp(
            prediction["signal_time"]
        )

        if (
            pd.isna(timestamp)
            or timestamp.tzinfo is None
            or timestamp.tz_convert("UTC") != signal
        ):
            raise ValueError("Stale or unexpected prediction")

        session = signal.tz_convert(
            "America/New_York"
        ).date().isoformat()

        if prediction["session"] != session:
            raise ValueError("Session mismatch")

        forecasts = prediction["predictions"]

        if set(forecasts) != {"15", "30", "60"}:
            raise ValueError("Missing or unexpected horizons")

        for horizon in self.HORIZONS:

            forecast = forecasts[str(horizon)]

            probability = forecast["profit_probability"]

            expected_return = forecast[
                "predicted_net_return"
            ]

            for value in [probability, expected_return]:

                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise ValueError("Invalid numerical prediction")

            if not 0 <= probability <= 1:
                raise ValueError("Invalid probability")

    # 2. Select eligible opportunities (demo only)

    def select_candidates(self, prediction):

        candidates = []

        for horizon in self.HORIZONS:

            forecast = prediction["predictions"][
                str(horizon)
            ]

            probability = forecast["profit_probability"]

            expected_return = forecast[
                "predicted_net_return"
            ]

            if (
                probability >= self.probability_threshold
                and expected_return > self.minimum_return
            ):

                candidates.append({

                    "horizon_min": horizon,

                    "profit_probability": probability,

                    "predicted_net_return": expected_return

                })

        return candidates

    # 3. Main decision method

    def decide(
        self,
        prediction,
        *,
        signal_time,
        has_open_position
    ):

        signal = pd.Timestamp(signal_time)

        if pd.isna(signal) or signal.tzinfo is None:
            raise ValueError("Invalid decision timestamp")

        signal = signal.tz_convert("UTC")

        if type(has_open_position) is not bool:
            raise ValueError("Invalid position state")

        # Default decision: do not open a position

        decision = {

            "ticker": "INTC",

            "model_version": "V5",

            "model_run_id": self.model_run_id,

            "signal_time": signal.isoformat(),

            "session": signal.tz_convert(
                "America/New_York"
            ).date().isoformat(),

            "mode": self.mode,

            "portfolio_scope": self.mode,

            "policy": self.policy,

            "action": "HOLD",

            "reason": None,

            "horizon_min": None,

            "predicted_net_return": None,

            "profit_probability": None,

            "eligible_horizons": []
        }

        # 4. Prevent simultaneous positions

        if has_open_position:

            decision["reason"] = "POSITION_ALREADY_OPEN"

            return decision

        # 5. Handle unavailable predictions

        if prediction is None:

            decision["reason"] = "NO_PREDICTION"

            return decision

        # 6. Reject invalid predictions

        try:

            self.validate_prediction(
                prediction,
                signal
            )

        except (ValueError, KeyError, TypeError, OverflowError) as error:

            decision["reason"] = "INVALID_PREDICTION"

            decision["error"] = str(error)

            return decision

        # 7. Respect the frozen official policy

        if self.policy == CASH:

            decision["reason"] = "FROZEN_CASH_POLICY"
            return decision

        if self.policy == DELAYED and not is_delayed_signal(signal):
            decision["reason"] = "OUTSIDE_DELAYED_SIGNAL_GRID"
            return decision

        if self.policy == ACTIVE:

            if not is_active_signal(signal):

                decision["reason"] = "WAITING_OR_DAILY_EXPOSURE_LIMIT"
                return decision

            candidates = [
                {
                    "horizon_min": h,
                    "predicted_net_return": prediction["predictions"][str(h)]["predicted_net_return"],
                    "profit_probability": prediction["predictions"][str(h)]["profit_probability"],
                }
                for h in self.HORIZONS
            ]

            best = max(
                candidates,
                key=lambda c: (
                    c["predicted_net_return"],
                    c["profit_probability"],
                    -c["horizon_min"]
                )
            )

            decision.update(best)

            decision["action"] = "BUY"

            decision["reason"] = "ACTIVE_EXPOSURE_FIRST_SIGNAL"

            decision["eligible_horizons"] = self.HORIZONS.copy()

            return decision

        if self.policy == RANKED:
            if not is_ranked_signal(signal):
                decision["reason"] = "OUTSIDE_RANKED_SIGNAL_GRID"
                return decision

            forecast = prediction["predictions"][str(RANKED_HORIZON)]
            decision.update({
                "horizon_min": RANKED_HORIZON,
                "predicted_net_return": forecast["predicted_net_return"],
                "profit_probability": forecast["profit_probability"],
                "profit_score_threshold": RANKED_THRESHOLD
            })

            if forecast["profit_probability"] < RANKED_THRESHOLD:
                decision["reason"] = "RANKED_SCORE_BELOW_THRESHOLD"
                return decision

            decision["action"] = "BUY"
            decision["reason"] = "RANKED_FIXED_OPPORTUNITY"
            decision["eligible_horizons"] = [RANKED_HORIZON]
            return decision

        # 8. Demonstration mode / delayed threshold

        candidates = self.select_candidates(
            prediction
        )

        if not candidates:

            decision["reason"] = "NO_ELIGIBLE_OPPORTUNITY"

            return decision

        # Choose highest predicted net return.
        # Tie-break: probability, then shorter horizon.

        best = max(
            candidates,
            key=lambda candidate: (
                candidate["predicted_net_return"],
                candidate["profit_probability"],
                -candidate["horizon_min"]
            )
        )

        decision.update(best)

        decision["action"] = "BUY"

        decision["reason"] = ("DELAYED_THRESHOLD_OPPORTUNITY" if self.policy == DELAYED else "DEMO_OPPORTUNITY")

        decision["eligible_horizons"] = [
            candidate["horizon_min"]
            for candidate in candidates
        ]

        return decision

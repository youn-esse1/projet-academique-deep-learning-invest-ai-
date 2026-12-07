
# ============================================================
# INVEST AI V4 - STRATEGY AGENT
# ============================================================

# 1. IMPORTS

import math


# ============================================================
# 2. STRATEGY AGENT
# ============================================================

class StrategyV4Agent:

    def __init__(
        self,
        horizon_minutes=15,
        min_buy_probability=0.40
    ):

        if horizon_minutes <= 0:
            raise ValueError("Invalid horizon")

        if not 0 <= min_buy_probability <= 1:
            raise ValueError("Invalid threshold")

        self.horizon_minutes = horizon_minutes

        self.min_buy_probability = (
            min_buy_probability
        )

        self.horizon_key = (
            f"{horizon_minutes}m"
        )

    # ========================================================
    # 3. MAKE TRADING DECISION
    # ========================================================

    def decide(
        self,
        prediction,
        position_open=False,
        exit_due=False
    ):

        # CASE 1: A position must be closed
        if position_open and exit_due:

            return {
                "agent": "Strategy Agent V4",
                "action": "SELL",
                "reason": "Scheduled exit reached",
                "horizon_minutes": self.horizon_minutes
            }

        # CASE 2: Already holding a position
        if position_open:

            return {
                "agent": "Strategy Agent V4",
                "action": "HOLD",
                "reason": "Position already open",
                "horizon_minutes": self.horizon_minutes
            }

        if exit_due:
            raise ValueError(
                "Cannot exit without an open position"
            )

        # CASE 3: Analyze Deep Learning prediction
        horizons = prediction.get("horizons", {})

        if self.horizon_key not in horizons:
            raise ValueError(
                f"Missing horizon: {self.horizon_key}"
            )

        result = horizons[self.horizon_key]

        probabilities = result["probabilities"]

        required = ("SELL", "HOLD", "BUY")

        if any(
            name not in probabilities
            for name in required
        ):
            raise ValueError(
                "Missing prediction probabilities"
            )

        probs = {
            name: float(probabilities[name])
            for name in required
        }

        if any(
            not math.isfinite(p) or not 0 <= p <= 1
            for p in probs.values()
        ):
            raise ValueError(
                "Invalid probabilities"
            )

        if not math.isclose(
            sum(probs.values()),
            1.0,
            abs_tol=1e-4
        ):
            raise ValueError(
                "Probabilities must sum to 1"
            )

        signal = result["signal"]
        expected_signal = max(
            probs,
            key=probs.get
        )

        if signal != expected_signal:
            raise ValueError(
                "Model signal and probabilities disagree"
            )

        buy_probability = probs["BUY"]

        # CASE 4: BUY opportunity
        if (
            signal == "BUY"
            and buy_probability
            >= self.min_buy_probability
        ):

            return {
                "agent": "Strategy Agent V4",
                "action": "BUY",
                "reason": "TCN BUY signal passed threshold",
                "buy_probability": buy_probability,
                "horizon_minutes": self.horizon_minutes
            }

        # CASE 5: No qualifying opportunity
        return {
            "agent": "Strategy Agent V4",
            "action": "HOLD",
            "reason": "No qualifying BUY signal",
            "buy_probability": buy_probability,
            "horizon_minutes": self.horizon_minutes
        }

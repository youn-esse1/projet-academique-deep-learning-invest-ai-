
# ============================================================
# INVEST AI - ANALYZE 2-YEAR INTRADAY SIGNALS
# ============================================================

import numpy as np
import torch

from src.ml.gru_intraday import GRUIntraday


def main():

    # 1. LOAD VALIDATION DATA

    with np.load(
        "data/processed/intel_intraday_5m_alpaca.npz"
    ) as data:
        X_val = torch.tensor(
            data["X_val"], dtype=torch.float32
        )
        y_val = data["y_val"].copy()

    # 2. LOAD TRAINED MODEL

    checkpoint = torch.load(
        "models/gru_intel_intraday_5m_2y.pt",
        map_location="cpu",
        weights_only=True
    )

    model = GRUIntraday(
        input_size=checkpoint["input_size"],
        hidden_size=checkpoint["hidden_size"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    model.eval()

    # 3. PREDICT

    with torch.no_grad():
        predictions = (
            model(X_val).squeeze(-1).numpy()
            / checkpoint["target_scale"]
        )

    # 4. TRADING COST

    fee_bps = 10
    slippage_bps = 5

    round_trip_cost = 2 * (
        fee_bps + slippage_bps
    ) / 10000

    # 5. ANALYSIS

    buy_signals = predictions > round_trip_cost

    direction_accuracy = np.mean(
        (predictions > 0) == (y_val > 0)
    )

    print("\n=== INTRADAY SIGNAL ANALYSIS ===")

    print("Validation samples:", len(predictions))

    print(
        f"Mean prediction: {predictions.mean() * 100:.4f}%"
    )

    print(
        f"Maximum prediction: {predictions.max() * 100:.4f}%"
    )

    print(
        f"Minimum prediction: {predictions.min() * 100:.4f}%"
    )

    print(
        f"Direction accuracy: {direction_accuracy * 100:.2f}%"
    )

    print(
        f"Estimated round-trip cost: {round_trip_cost * 100:.2f}%"
    )

    print("BUY signals above cost:", int(buy_signals.sum()))


if __name__ == "__main__":
    main()

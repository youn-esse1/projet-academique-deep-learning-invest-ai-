
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.agents.prediction_v5_agent import (
    PredictionV5Agent,
    PredictionUnavailable
)


MODEL_DIR = Path(
    "results/experiments/v5/final_models/"
    "20261127T040641047972Z"
)

REFERENCE = Path(
    "results/experiments/v5/holdout_evaluation/"
    "20261127T040953044270Z/holdout_predictions.csv"
)

FEATURES = Path(
    "data/processed/intel_features_v5.csv"
)

HORIZONS = [15, 30, 60]


def expect_unavailable(agent, features, signal):

    try:

        agent.predict(features, signal)

    except PredictionUnavailable as error:

        print("Correctly rejected:", error)

        return

    raise AssertionError(
        "Invalid input was not rejected"
    )


if __name__ == "__main__":

    agent = PredictionV5Agent(MODEL_DIR)

    print("Device:", agent.device)

    features = pd.read_csv(FEATURES)

    features["bar_end"] = pd.to_datetime(
        features["bar_end"],
        utc=True
    )

    features["session"] = pd.to_datetime(
        features["session"]
    ).dt.date

    # Read saved predictions only, not realized returns

    columns = ["signal_time"]

    for horizon in HORIZONS:

        for name in ["tcn", "gru", "ensemble"]:

            columns.extend([
                f"{name}_return_{horizon}m",
                f"{name}_probability_{horizon}m"
            ])

    reference = pd.read_csv(
        REFERENCE,
        usecols=columns
    )

    reference["signal_time"] = pd.to_datetime(
        reference["signal_time"],
        utc=True
    )

    reference = reference.sort_values(
        "signal_time"
    ).reset_index(drop=True)

    indices = np.linspace(
        0, len(reference) - 1, 12,
        dtype=int
    )

    # 1. Check individual and ensemble predictions

    for index in indices:

        row = reference.iloc[index]

        signal = row["signal_time"]

        session = signal.tz_convert(
            "America/New_York"
        ).date()

        day_features = features.loc[
            features["session"] == session
        ]

        result = agent.predict(
            day_features,
            signal
        )

        for horizon in HORIZONS:

            prediction = result["predictions"][
                str(horizon)
            ]

            for model in ["TCN", "GRU"]:

                individual = prediction["models"][model]

                prefix = model.lower()

                np.testing.assert_allclose(
                    individual["net_return"],
                    row[f"{prefix}_return_{horizon}m"],
                    rtol=1e-4,
                    atol=1e-7
                )

                np.testing.assert_allclose(
                    individual["probability"],
                    row[f"{prefix}_probability_{horizon}m"],
                    rtol=1e-4,
                    atol=1e-5
                )

            np.testing.assert_allclose(
                prediction["predicted_net_return"],
                row[f"ensemble_return_{horizon}m"],
                rtol=1e-4,
                atol=1e-7
            )

            np.testing.assert_allclose(
                prediction["profit_probability"],
                row[f"ensemble_probability_{horizon}m"],
                rtol=1e-4,
                atol=1e-5
            )

        print(f"Prediction parity: PASSED | {signal}")

    # 2. Future observation independence

    prefix = day_features.loc[
        day_features["bar_end"] <= signal
    ]

    prefix_result = agent.predict(
        prefix,
        signal
    )

    for horizon in HORIZONS:

        for field in [
            "predicted_net_return",
            "profit_probability"
        ]:

            np.testing.assert_allclose(
                result["predictions"][str(horizon)][field],
                prefix_result["predictions"][str(horizon)][field],
                rtol=1e-5,
                atol=1e-7
            )

    print("\nFuture observation independence: PASSED")

    # 3. Missing latest bar

    missing_latest = prefix.loc[
        prefix["bar_end"] != signal
    ]

    expect_unavailable(
        agent,
        missing_latest,
        signal
    )

    # 4. Missing internal bar

    missing_internal = prefix.loc[
        prefix["bar_end"]
        != signal - pd.Timedelta(minutes=5)
    ]

    expect_unavailable(
        agent,
        missing_internal,
        signal
    )

    # 5. Invalid features

    invalid = prefix.copy()

    invalid.loc[
        invalid["bar_end"] == signal,
        agent.feature_names[0]
    ] = np.nan

    expect_unavailable(
        agent,
        invalid,
        signal
    )

    # 6. Example output

    print("\n========== EXAMPLE PREDICTION ==========")

    print(json.dumps(result, indent=4))

    print("\nAll Prediction Agent V5 tests passed.")
    print("No model was retrained.")
    print("Official portfolio was not modified.")

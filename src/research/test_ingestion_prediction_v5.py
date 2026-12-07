
import tempfile

from pathlib import Path

import numpy as np

from src.agents.prediction_v5_agent import (
    PredictionV5Agent
)

from tests.support.ingestion import (
    AS_OF,
    RAW,
    DAILY,
    file_hash,
    prepare_pipeline
)


MODEL_DIR = Path(
    "results/experiments/v5/final_models/"
    "20261127T040641047972Z"
)


if __name__ == "__main__":

    original_hashes = {
        path: file_hash(path)
        for path in (RAW, DAILY)
    }

    with tempfile.TemporaryDirectory() as temp:

        # 1. Prepare isolated pipeline

        pipeline, _ = prepare_pipeline(
            Path(temp)
        )

        # 2. Execute ingestion

        ingestion = pipeline.run_once(
            as_of=AS_OF
        )

        assert ingestion["signal_reason"] == "READY"

        assert ingestion["model_input_shape"] == (
            16, 19
        )

        features = ingestion["current_features"]

        assert len(features) == 66

        assert int(
            features["features_ready"].sum()
        ) == 52

        assert pipeline.daily_store.path.is_file()

        print("Incremental ingestion: PASSED")

        # 3. Load frozen V5 models

        predictor = PredictionV5Agent(
            MODEL_DIR
        )

        # 4. Generate predictions

        prediction = predictor.predict(
            features,
            AS_OF
        )

        assert prediction["ticker"] == "INTC"

        assert prediction["model_version"] == "V5"

        assert prediction["model_run_id"] == MODEL_DIR.name

        assert prediction["signal_time"] == AS_OF.isoformat()

        assert set(prediction["predictions"]) == {
            "15", "30", "60"
        }

        print(
            "\n========== HISTORICAL PIPELINE PREDICTION =========="
        )

        # 5. Validate predictions and ensemble

        for horizon, values in prediction["predictions"].items():

            predicted_return = values[
                "predicted_net_return"
            ]

            probability = values[
                "profit_probability"
            ]

            assert np.isfinite(
                predicted_return
            )

            assert 0 <= probability <= 1

            expected_return = (

                values["models"]["TCN"]["net_return"]

                + values["models"]["GRU"]["net_return"]

            ) / 2

            expected_probability = (

                values["models"]["TCN"]["probability"]

                + values["models"]["GRU"]["probability"]

            ) / 2

            np.testing.assert_allclose(

                predicted_return,

                expected_return,

                atol=1e-8
            )

            np.testing.assert_allclose(

                probability,

                expected_probability,

                atol=1e-7
            )

            print(
                f"{horizon}m | "
                f"Net return: {predicted_return:.6%} | "
                f"Profit probability: {probability:.4f}"
            )

        print("\nEnsemble verification: PASSED")

        print("Feature-to-model integration: PASSED")

    # 6. Verify historical file integrity

    for path, original in original_hashes.items():

        assert file_hash(path) == original

    print("No model was retrained.")

    print("No real API request was made.")

    print("No historical dataset was modified.")

    print("\nAll ingestion-to-prediction tests passed.")

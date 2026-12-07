
from pathlib import Path
from uuid import uuid4

import pandas as pd

from src.agents.prediction_v5_agent import PredictionV5Agent
from src.agents.orchestrator_v5 import MultiAgentOrchestratorV5
from src.blockchain.v5_recorder import V5LedgerRecorder
from src.simulation.state_store import SimulationStateError


class OfficialSimulationRunner:

    MAX_HORIZON = 60
    WINDOW_SIZE = 16
    DATA_DELAY_MINUTES = 20

    def __init__(self, state, pipeline, model_dir):

        self.state = state
        self.pipeline = pipeline
        self.model_dir = Path(model_dir).resolve()

        if self.model_dir.name != self.state.model_run_id:

            raise SimulationStateError(
                "Model run ID mismatch"
            )

        # Load and verify frozen V5 models

        self.predictor = PredictionV5Agent(
            self.model_dir
        )

        # Compatibility between Prediction Agent
        # and Multi-Agent Orchestrator

        if not hasattr(self.predictor, "model_run_id"):

            self.predictor.model_run_id = (
                self.predictor.model_dir.name
            )

        if (
            self.predictor.model_run_id
            != self.state.model_run_id
        ):

            raise SimulationStateError(
                "Prediction Agent model run ID mismatch"
            )

        print("Prediction Agent compatibility: PASSED")
        print("Model run ID:", self.predictor.model_run_id)

    # 1. Verify minute data completeness

    def minutes_complete(self, minutes, expected):

        if minutes.empty:
            return False

        actual = pd.DatetimeIndex(
            pd.to_datetime(
                minutes["timestamp"],
                utc=True
            )
        )

        return (
            not actual.has_duplicates
            and actual.is_monotonic_increasing
            and expected.difference(actual).empty
            and actual.difference(expected).empty
        )

    # 2. Prepare completed trading session

    def prepare_session(self, session):

        market = self.pipeline.calendar.get_session(
            session
        )

        if market is None:

            raise SimulationStateError(
                f"Invalid trading session: {session}"
            )

        market_close = market["market_close"]

        expected = self.pipeline.calendar.expected_minutes(
            session
        )

        minutes = self.pipeline.minute_store.load_session(
            session
        )

        # Download missing minute candles

        if not self.minutes_complete(minutes, expected):

            last_timestamp = (
                self.pipeline.minute_store.last_timestamp()
            )

            if last_timestamp is None:

                raise SimulationStateError(
                    "Operational bootstrap required"
                )

            if last_timestamp >= market_close:

                raise SimulationStateError(
                    "Incomplete historical session requires repair"
                )

            self.pipeline.run_once(
                as_of=market_close
            )

            minutes = self.pipeline.minute_store.load_session(
                session
            )

        # Reject incomplete sessions

        if not self.minutes_complete(minutes, expected):

            raise SimulationStateError(
                f"Incomplete market data: {session}"
            )

        # Aggregate 1m candles into 5m candles

        five_minute = (
            self.pipeline.aggregator.aggregate_session(
                session,
                as_of=market_close,
                persist=True
            )
        )

        # Retrieve previous completed daily context

        daily = self.pipeline.daily_store.refresh_for_session(
            session,
            as_of=market_close
        )

        # Generate all 19 V5 features

        features = self.pipeline.feature_engine.build_session(
            five_minute,
            daily,
            as_of=market_close
        )

        if len(features) != len(expected) // 5:

            raise SimulationStateError(
                "Incorrect number of feature rows"
            )

        if not features["timestamp"].is_monotonic_increasing:

            raise SimulationStateError(
                "Unsorted session features"
            )

        if features["timestamp"].duplicated().any():

            raise SimulationStateError(
                "Duplicate session features"
            )

        print("\n========== SESSION DATA READY ==========")

        print("Session:", session)
        print("1m candles:", len(minutes))
        print("5m candles:", len(features))

        return minutes, features, market

    # 3. Check prediction availability

    def signal_available(
        self,
        history,
        signal_time,
        market_close
    ):

        if signal_time.minute % 5 != 0:
            return False

        # All prediction horizons must fit the session

        if (
            signal_time
            + pd.Timedelta(minutes=self.MAX_HORIZON)
            > market_close
        ):
            return False

        # TCN requires 16 consecutive observations

        if len(history) < self.WINDOW_SIZE:
            return False

        window = history.tail(
            self.WINDOW_SIZE
        )

        if not window["features_ready"].all():
            return False

        if window["bar_end"].iloc[-1] != signal_time:
            return False

        # Check temporal continuity

        actual = pd.DatetimeIndex(
            window["bar_end"]
        )

        expected = pd.date_range(
            end=signal_time,
            periods=self.WINDOW_SIZE,
            freq="5min"
        )

        if not actual.difference(expected).empty:
            return False

        if not expected.difference(actual).empty:
            return False

        return True

    # 4. Replay completed session chronologically

    def replay_session(
        self,
        orchestrator,
        minutes,
        features,
        market_close
    ):

        processed_signals = set()

        for bar in minutes.itertuples(index=False):

            timestamp = pd.Timestamp(
                bar.timestamp
            )

            # At the beginning of the minute,
            # only the opening price is available

            orchestrator.on_minute_open(
                timestamp,
                float(bar.open)
            )

            # At the end of the minute,
            # high, low and close become available

            orchestrator.on_minute_close(
                timestamp,
                high=float(bar.high),
                low=float(bar.low),
                close=float(bar.close)
            )

            signal_time = (
                timestamp
                + pd.Timedelta(minutes=1)
            )

            if signal_time.minute % 5 != 0:
                continue

            # Prevent future feature leakage

            history = features.loc[
                features["bar_end"] <= signal_time
            ].copy()

            if not self.signal_available(
                history,
                signal_time,
                market_close
            ):
                continue

            # Prevent duplicate prediction signals

            if signal_time in processed_signals:

                raise SimulationStateError(
                    f"Duplicate signal: {signal_time}"
                )

            orchestrator.on_signal(
                history,
                signal_time
            )

            processed_signals.add(signal_time)

        return len(processed_signals)

    # 5. Verify official portfolio invariants

    def verify_execution(
        self,
        orchestrator,
        signal_count
    ):

        portfolio = orchestrator.execution.snapshot()

        report = orchestrator.report()

        if portfolio["cash"] != self.state.INITIAL_CASH:

            raise SimulationStateError(
                "Unexpected cash balance"
            )

        if portfolio["equity"] != self.state.INITIAL_CASH:

            raise SimulationStateError(
                "Unexpected portfolio equity"
            )

        if portfolio["number_of_trades"] != 0:

            raise SimulationStateError(
                "Unexpected official trade"
            )

        if portfolio["has_open_position"]:

            raise SimulationStateError(
                "Unexpected open position"
            )

        if portfolio["has_pending_order"]:

            raise SimulationStateError(
                "Unexpected pending execution order"
            )

        if report["pending_order"]:

            raise SimulationStateError(
                "Unexpected pending orchestrator order"
            )

        # Verify recorded multi-agent events

        event_types = [
            event["event_type"]
            for event in orchestrator.events
        ]

        if "PAPER_TRADE" in event_types:

            raise SimulationStateError(
                "Unexpected paper trade in official ledger"
            )

        if "PREDICTION_UNAVAILABLE" in event_types:

            raise SimulationStateError(
                "Prediction failed during official replay"
            )

        if signal_count == 0:

            raise SimulationStateError(
                "No admissible prediction signal"
            )

        if event_types.count("PREDICTION") != signal_count:

            raise SimulationStateError(
                "Prediction count mismatch"
            )

        if event_types.count("STRATEGY_DECISION") != signal_count:

            raise SimulationStateError(
                "Strategy decision count mismatch"
            )

        print("Official CASH policy: PASSED")
        print("Prediction consistency: PASSED")
        print("Duplicate signal protection: PASSED")

        return portfolio

    # 6. Process the next uncommitted session

    def run_next(self):

        # Verify previous committed sessions

        self.state.audit()

        snapshot = self.state.snapshot()

        session = snapshot["next_session"]

        if session is None:

            return {
                "status": "COMPLETE",
                "state": snapshot
            }

        market = self.pipeline.calendar.get_session(
            session
        )

        if market is None:

            raise SimulationStateError(
                "Invalid next trading session"
            )

        # Wait until the market is closed
        # and the configured data delay has elapsed

        ready_at = (
            market["market_close"]
            + pd.Timedelta(
                minutes=self.DATA_DELAY_MINUTES
            )
        )

        now = pd.Timestamp.now(tz="UTC")

        if now < ready_at:

            return {
                "status": "WAITING_FOR_CLOSE",
                "session": session,
                "ready_at": ready_at.isoformat()
            }

        print("\n========== OFFICIAL SESSION REPLAY ==========")
        print("Session:", session)

        # Prepare market data and features

        minutes, features, market = self.prepare_session(
            session
        )

        # Generate a unique replay attempt ID

        run_id = (
            f"official_{session.replace('-', '')}_"
            f"{uuid4().hex[:12]}"
        )

        # Initialize blockchain recorder

        recorder = V5LedgerRecorder(
            run_id=run_id,
            mode="official",
            output_root=self.state.ledger_root
        )

        # Initialize the four-agent orchestrator

        orchestrator = MultiAgentOrchestratorV5(
            self.model_dir,
            mode="official",
            prediction_agent=self.predictor,
            ledger_recorder=recorder
        )

        print("Multi-Agent Orchestrator: INITIALIZED")

        # Replay all completed minute candles

        signal_count = self.replay_session(
            orchestrator,
            minutes,
            features,
            market["market_close"]
        )

        # Validate portfolio and decisions

        portfolio = self.verify_execution(
            orchestrator,
            signal_count
        )

        # Finalize blockchain

        ledger_result = orchestrator.finalize_ledger()

        if not ledger_result["valid"]:

            raise SimulationStateError(
                "Invalid blockchain hash chain"
            )

        if ledger_result["portfolio_scope"] != "official":

            raise SimulationStateError(
                "Invalid blockchain portfolio scope"
            )

        ledger_path = Path(
            ledger_result["path"]
        ).resolve()

        if not ledger_path.is_file():

            raise SimulationStateError(
                "Blockchain file was not saved"
            )

        actual_hash = self.state.file_hash(
            ledger_path
        )

        if actual_hash != ledger_result["sha256"]:

            raise SimulationStateError(
                "Ledger file hash mismatch"
            )

        print("Blockchain verification: PASSED")

        # Commit the session to SQLite

        committed = self.state.commit_session(

            session,

            cash=portfolio["cash"],

            equity=portfolio["equity"],

            trade_count=portfolio["number_of_trades"],

            signal_count=signal_count,

            has_open_position=portfolio["has_open_position"],

            has_pending_order=portfolio["has_pending_order"],

            ledger_path=ledger_path
        )

        # Verify persistent state after commit

        self.state.audit()

        result = {

            "status": (
                "COMMITTED"
                if committed
                else "ALREADY_COMMITTED"
            ),

            "session": session,

            "minute_candles": len(minutes),

            "five_minute_candles": len(features),

            "signal_count": signal_count,

            "ledger": ledger_result,

            "state": self.state.snapshot()
        }

        print("\n========== OFFICIAL SESSION SUMMARY ==========")

        print("Session:", session)

        print("Signals:", signal_count)

        print("Cash:", portfolio["cash"])

        print("Equity:", portfolio["equity"])

        print("Trades:", portfolio["number_of_trades"])

        print("Ledger blocks:", ledger_result["blocks"])

        print("Status:", result["status"])

        return result

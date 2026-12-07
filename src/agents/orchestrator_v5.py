import pandas as pd

from src.agents.trading_policy_v5 import resolve_policy

from src.agents.prediction_v5_agent import (
    PredictionV5Agent,
    PredictionUnavailable
)

from src.agents.strategy_v5_agent import StrategyV5Agent

from src.agents.execution_v5_agent import ExecutionV5Agent


class MultiAgentOrchestratorV5:

    def __init__(
        self,
        model_dir,
        mode="official",
        prediction_agent=None,
        ledger_recorder=None,
        policy=None
    ):

        if mode not in ["official", "demo"]:
            raise ValueError("Invalid orchestrator mode")

        self.mode = mode
        self.policy = resolve_policy(mode, policy)

        # 1. Initialize agents

        self.prediction = (
            prediction_agent
            if prediction_agent is not None
            else PredictionV5Agent(model_dir)
        )

        self.strategy = StrategyV5Agent(
            model_dir,
            mode=mode,
            policy=self.policy
        )

        self.execution = ExecutionV5Agent(
            model_dir,
            mode=mode,
            policy=self.policy
        )

        self.risk = self.execution.risk

        self.model_run_id = self.execution.risk.model_run_id

        if self.prediction.model_run_id != self.model_run_id:
            raise ValueError("Model run mismatch")

        # 2. Optional HashLedger recorder

        if ledger_recorder is not None:

            if ledger_recorder.mode != mode:
                raise ValueError("Ledger portfolio scope mismatch")

            if ledger_recorder.finalized:
                raise ValueError("Ledger already finalized")

        self.ledger_recorder = ledger_recorder

        # 3. Pending orders and event history

        self.pending_order = None

        self.events = []

        print(f"Orchestrator V5 initialized: {mode}")

        if self.ledger_recorder is not None:

            print(
                "HashLedger enabled:",
                self.ledger_recorder.run_id
            )

    # 4. Central event recording

    def record_event(
        self,
        event_type,
        agent,
        payload,
        timestamp
    ):

        timestamp = self.risk.utc_timestamp(
            timestamp
        )

        event = {

            "sequence": len(self.events) + 1,

            "event_type": event_type,

            "timestamp_utc": timestamp.isoformat(),

            "agent": agent,

            "model_version": "V5",

            "model_run_id": self.model_run_id,

            "portfolio_scope": self.mode,

            "payload": payload
        }

        # Persist to the original HashLedger implementation
        # through the V5 adapter

        if self.ledger_recorder is not None:

            block = self.ledger_recorder.append(

                event_type=event_type,

                agent=agent,

                details=payload,

                timestamp=timestamp.isoformat()
            )

            event["ledger_index"] = block["index"]

            event["ledger_hash"] = block["hash"]

        self.events.append(event)

        return event

    # 5. Process a five-minute decision

    def on_signal(self, features, signal_time):

        signal = self.risk.utc_timestamp(signal_time)

        if self.execution.current_bar is not None:

            return {
                "status": "SKIPPED",
                "reason": "MINUTE_NOT_CLOSED"
            }

        if self.execution.as_of is None:

            return {
                "status": "SKIPPED",
                "reason": "EXECUTION_CLOCK_NOT_INITIALIZED"
            }

        if self.execution.as_of != signal:

            return {
                "status": "SKIPPED",
                "reason": "SIGNAL_CLOCK_MISMATCH"
            }

        if self.pending_order is not None:

            return {
                "status": "SKIPPED",
                "reason": "PENDING_ORDER_EXISTS"
            }

        # 6. Record market data availability

        feature_count = len(
            getattr(self.prediction, "feature_names", [])
        )

        window = getattr(
            self.prediction,
            "required_window",
            None
        )

        self.record_event(

            "MARKET_DATA_RECEIVED",

            "market_data",

            {
                "ticker": "INTC",
                "signal_time": signal.isoformat(),
                "feature_count": feature_count,
                "required_window": window
            },

            signal
        )

        # 7. Prediction Agent

        try:

            prediction = self.prediction.predict(
                features,
                signal
            )

        except PredictionUnavailable as error:

            return self.record_event(

                "PREDICTION_UNAVAILABLE",

                "prediction",

                {
                    "signal_time": signal.isoformat(),
                    "reason": str(error)
                },

                signal
            )

        self.record_event(

            "PREDICTION",

            "prediction",

            prediction,

            signal
        )

        # 8. Strategy Agent

        decision = self.strategy.decide(

            prediction,

            signal_time=signal,

            has_open_position=(
                self.execution.position is not None
            )
        )

        decision_event = self.record_event(

            "STRATEGY_DECISION",

            "strategy",

            decision,

            signal
        )

        # 9. Schedule a BUY for the next minute

        if decision["action"] == "BUY":

            expected_entry = (
                signal + pd.Timedelta(minutes=1)
            )

            self.pending_order = {

                "decision": decision,

                "signal_time": signal,

                "entry_time": expected_entry
            }

            decision_event["pending_entry_time"] = (
                expected_entry.isoformat()
            )

        # Preserve the previous public return structure

        response = dict(decision_event)

        response["payload"] = {

            "prediction": prediction,

            "decision": decision
        }

        return response

    # 10. Process one-minute opening

    def on_minute_open(
        self,
        timestamp,
        opening_price
    ):

        timestamp = self.risk.utc_timestamp(timestamp)

        snapshot = self.execution.open_minute(
            timestamp,
            opening_price
        )

        order_result = None

        if self.pending_order is not None:

            expected = self.pending_order["entry_time"]

            decision = self.pending_order["decision"]

            # Wait for the exact entry minute

            if timestamp < expected:

                order_result = {
                    "status": "WAITING",
                    "reason": "ENTRY_TIME_NOT_REACHED"
                }

            elif timestamp > expected:

                order_result = {
                    "status": "CANCELLED",
                    "reason": "ENTRY_TIME_EXPIRED"
                }

                self.record_event(

                    "ORDER_EXPIRED",

                    "orchestrator",

                    order_result,

                    timestamp
                )

                self.pending_order = None

            else:

                # 11. Risk Agent

                risk_plan = self.risk.assess(

                    decision,

                    portfolio=snapshot,

                    entry_time=timestamp,

                    entry_price=opening_price
                )

                self.record_event(

                    "RISK_DECISION",

                    "risk",

                    risk_plan,

                    timestamp
                )

                if risk_plan["status"] == "APPROVED":

                    # 12. Order submission

                    self.record_event(

                        "ORDER_SUBMITTED",

                        "orchestrator",

                        {
                            "decision": decision,
                            "risk_plan": risk_plan
                        },

                        timestamp
                    )

                    # 13. Execution Agent

                    order_result = self.execution.execute_entry(

                        decision,

                        risk_plan
                    )

                    if order_result["status"] == "FILLED":

                        self.record_event(

                            "PAPER_TRADE",

                            "execution",

                            {
                                "side": "BUY",
                                "execution": order_result
                            },

                            timestamp
                        )

                        self.record_event(

                            "PORTFOLIO_MARK",

                            "execution",

                            self.execution.snapshot(),

                            timestamp
                        )

                    else:

                        self.record_event(

                            "ORDER_REJECTED",

                            "execution",

                            order_result,

                            timestamp
                        )

                else:

                    order_result = risk_plan

                    self.record_event(

                        "ORDER_REJECTED",

                        "risk",

                        risk_plan,

                        timestamp
                    )

                self.pending_order = None

        return {

            "status": "MINUTE_OPENED",

            "timestamp": timestamp.isoformat(),

            "portfolio": snapshot,

            "order_result": order_result
        }

    # 14. Process one-minute closing

    def on_minute_close(
        self,
        timestamp,
        high,
        low,
        close
    ):

        trade = self.execution.close_minute(

            timestamp,

            high,

            low,

            close
        )

        if trade is not None:

            observed_at = pd.Timestamp(
                trade["observed_at"]
            )

            # Stop-loss events are recorded separately

            if trade["exit_reason"] in [
                "STOP_LOSS",
                "STOP_GAP"
            ]:

                self.record_event(

                    "STOP_LOSS_TRIGGERED",

                    "execution",

                    trade,

                    observed_at
                )

            # Record SELL execution

            self.record_event(

                "PAPER_TRADE",

                "execution",

                {
                    "side": "SELL",
                    "execution": trade
                },

                observed_at
            )

            # Record portfolio after execution

            self.record_event(

                "PORTFOLIO_MARK",

                "execution",

                self.execution.snapshot(),

                observed_at
            )

            return {
                "status": "TRADE_CLOSED",
                "trade": trade
            }

        return {
            "status": "MINUTE_CLOSED",
            "trade": None
        }

    # 15. Finalize HashLedger

    def finalize_ledger(self):

        if self.ledger_recorder is None:

            raise RuntimeError(
                "No HashLedger recorder configured"
            )

        if self.pending_order is not None:

            raise RuntimeError(
                "Cannot finalize with a pending order"
            )

        if self.execution.position is not None:

            raise RuntimeError(
                "Cannot finalize with an open position"
            )

        if self.execution.current_bar is not None:

            raise RuntimeError(
                "Cannot finalize an open market minute"
            )

        if self.execution.as_of is None:

            raise RuntimeError(
                "Execution clock not initialized"
            )

        summary = {

            "system": "INVEST_AI_V5",

            "model_run_id": self.model_run_id,

            "portfolio_scope": self.mode,

            "total_agent_events": len(self.events),

            "portfolio": self.execution.report(),

            "pending_order": False,

            "open_position": False
        }

        return self.ledger_recorder.finalize(

            summary=summary,

            timestamp=self.execution.as_of
        )

    # 16. Global report

    def report(self):

        result = {

            "system": "INVEST_AI_V5",

            "mode": self.mode,

            "model_run_id": self.model_run_id,

            "pending_order": (
                self.pending_order is not None
            ),

            "portfolio": self.execution.report(),

            "number_of_events": len(self.events),

            "last_event_sequence": (
                self.events[-1]["sequence"]
                if self.events else None
            )
        }

        if self.ledger_recorder is not None:

            result["ledger"] = (
                self.ledger_recorder.snapshot()
            )

        return result

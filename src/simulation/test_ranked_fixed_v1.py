"""Synthetic integration test: no access to the official database or API."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import math
import pandas as pd

from src.simulation import delayed_live_v5 as live
from src.agents.trading_policy_v5 import (
    RANKED, ACTIVE, DELAYED, RANKED_THRESHOLD,
    is_ranked_signal, is_policy_signal, ranked_config,
)


def run_test():
    def t(hm):
        return pd.Timestamp(f"2026-12-02T{hm}:00Z")

    high = {t("17:00"), t("17:05"), t("18:05")}
    scheduled = high | {t("18:00"), t("19:10")}

    class PredictorFixture:
        def predict(self, features, signal_time):
            assert (features["bar_end"] <= signal_time).all()
            p = RANKED_THRESHOLD if signal_time in high else RANKED_THRESHOLD - 0.000001
            return {
                "ticker": "INTC", "model_version": "V5",
                "model_run_id": live.MODEL.name,
                "signal_time": signal_time.isoformat(),
                "session": signal_time.tz_convert("America/New_York").date().isoformat(),
                "predictions": {
                    str(h): {
                        "predicted_net_return": -0.0025,
                        # Other horizons have larger scores; ranked must ignore them.
                        "profit_probability": p if h == 60 else 0.99,
                        "models": {m: {"net_return": -0.0025,
                                       "probability": p if h == 60 else 0.99}
                                   for m in ("TCN", "GRU")}
                    } for h in (15, 30, 60)
                }
            }

    predictor = PredictorFixture()
    assert is_ranked_signal(t("17:00")) and is_ranked_signal(t("17:05"))
    assert is_ranked_signal(t("20:00"))
    assert not is_ranked_signal(t("16:55"))
    assert not is_ranked_signal(t("17:02"))
    assert not is_ranked_signal(t("20:05"))
    assert is_policy_signal(DELAYED, t("17:30"))
    assert not is_policy_signal(DELAYED, t("17:05"))
    assert live.allowed_transition(DELAYED, ACTIVE, 0)
    assert live.allowed_transition(ACTIVE, DELAYED, 1)
    assert live.allowed_transition(ACTIVE, RANKED, 1)
    assert live.allowed_transition(DELAYED, RANKED, 2)
    assert not live.allowed_transition(RANKED, ACTIVE, 2)

    with TemporaryDirectory(prefix="ranked_test_") as tmp, closing(
        live.connect(Path(tmp) / "isolated.sqlite3")
    ) as db:
        rec = live.read_chain(db)
        o = live.make_orchestrator(predictor, rec, RANKED)

        # Independently validate the risk gate and strategy grid.
        pred = predictor.predict(pd.DataFrame({"bar_end": [t("17:00")]}), t("17:00"))
        d = o.strategy.decide(pred, signal_time=t("17:00"), has_open_position=False)
        assert d["action"] == "BUY" and d["horizon_min"] == 60
        assert d["predicted_net_return"] < 0
        o.risk.validate_decision(d, t("17:01"))
        for bad in (
            {**d, "profit_probability": RANKED_THRESHOLD - 0.000001},
            {**d, "horizon_min": 15},
            {**d, "reason": "ACTIVE_EXPOSURE_FIRST_SIGNAL"},
            {**d, "signal_time": t("17:02").isoformat()},
        ):
            entry = pd.Timestamp(bad["signal_time"]) + pd.Timedelta(minutes=1)
            try:
                o.risk.validate_decision(bad, entry)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Risk accepted invalid decision: {bad}")
        bad_time = t("17:02")
        offgrid = o.strategy.decide(
            predictor.predict(pd.DataFrame({"bar_end": [bad_time]}), bad_time),
            signal_time=bad_time, has_open_position=False)
        assert offgrid["action"] == "HOLD"
        assert offgrid["reason"] == "OUTSIDE_RANKED_SIGNAL_GRID"
        print("SIGNAL GRID / INDEPENDENT RISK GATE: PASSED")

        # Simulate a legacy closed checkpoint, then an explicit transition.
        # This is solely a fixture; never writes or reads the real campaign DB.
        base = live.state_of(o)
        base.update({"session": "2026-12-01", "as_of": "2026-12-01T21:00:00+00:00",
                     "market_close": "2026-12-01T21:00:00+00:00", "mark_price": 50.0})
        rec.append("CONTINUATION_STARTED", "orchestrator", {
            "policy": DELAYED, "activation_utc": "2026-11-30T17:00:00+00:00",
            "state": live.state_of(o)
        })
        rec.append("MINUTE_CHECKPOINT", "execution", {"state": base}, base["as_of"])
        at = "2026-12-02T12:00:00+00:00"
        rec.append("POLICY_CHANGED", "orchestrator", {
            "from_policy": DELAYED, "to_policy": RANKED,
            "activation_utc": at, "effective_session": "2026-12-02",
            "effective_market_open": "2026-12-02T14:30:00+00:00",
            "ranked_config": ranked_config(), "state": base
        }, at)
        assert live.current_policy(rec.ledger.blocks) == (RANKED, pd.Timestamp(at))
        live.persist(db, rec, 0)
        live.restore(o, base)
        assert o.execution.cash == base["cash"]
        print("SYNTHETIC POLICY TRANSITION / CAPITAL PRESERVATION: PASSED")

        # Start the next session at the normal market open. Two 60m trades,
        # one HOLD during a position and two below-threshold HOLDs.
        for ts in pd.date_range(t("14:30"), t("19:10"), freq="min"):
            end = ts + pd.Timedelta(minutes=1)
            price = 51.0 if end in (t("18:00"), t("19:05")) else 50.0
            bar = SimpleNamespace(timestamp=ts, open=price,
                high=price + 0.1, low=price - 0.1, close=price, volume=10000)
            features = pd.DataFrame({"bar_end": [end]}) if end in scheduled else None
            live.apply_minute(db, rec, o, bar, features)
            # Recover both pending order and open position from SQLite.
            if end in (t("17:00"), t("17:02")):
                before = live.state_of(o)
                rec = live.read_chain(db)
                o = live.make_orchestrator(predictor, rec, RANKED)
                live.restore(o, rec.ledger.blocks[-1]["details"]["payload"]["state"])
                assert live.dumps(live.state_of(o)) == live.dumps(before)
                if end == t("17:00"):
                    assert o.pending_order is not None
                else:
                    assert o.execution.position is not None

        rec = live.read_chain(db)
        blocks = rec.ledger.blocks
        decisions = [b["details"]["payload"] for b in blocks if b["event_type"] == "STRATEGY_DECISION"]
        assert [d["action"] for d in decisions] == ["BUY", "HOLD", "HOLD", "BUY", "HOLD"]
        assert decisions[1]["reason"] == "POSITION_ALREADY_OPEN"
        assert decisions[2]["reason"] == "RANKED_SCORE_BELOW_THRESHOLD"
        sides = [b["details"]["payload"]["side"] for b in blocks if b["event_type"] == "PAPER_TRADE"]
        assert sides == ["BUY", "SELL", "BUY", "SELL"], sides
        risks = [b["details"]["payload"] for b in blocks if b["event_type"] == "RISK_DECISION"]
        assert len(risks) == 2 and all(r["status"] == "APPROVED" for r in risks)
        assert all(r["allocation_fraction"] <= 0.20 and r["risk_fraction"] <= 0.005 for r in risks)
        assert o.pending_order is None and o.execution.position is None
        assert len(o.execution.trades) == 2
        assert all(tr["horizon_min"] == 60 and tr["exit_reason"] == "TIME_EXIT" for tr in o.execution.trades)
        assert all(pd.Timestamp(tr["observed_at"]) == pd.Timestamp(tr["planned_exit_time"]) for tr in o.execution.trades)
        assert math.isclose(o.execution.cash, base["cash"] + sum(tr["net_pnl"] for tr in o.execution.trades), abs_tol=1e-6)
        assert o.execution.cash > base["cash"]
        assert live.current_policy(blocks)[0] == RANKED
        assert rec.ledger.verify()
        print("Decisions:", [d["action"] for d in decisions])
        print("Transactions:", sides)
        print("Closed trades:", len(o.execution.trades))
        print("RESTART / RISK LIMITS / CASH IDENTITY / BLOCKCHAIN: PASSED")
        print("RANKED FIXED SELF TEST: PASSED (synthetic only)")


if __name__ == "__main__":
    run_test()

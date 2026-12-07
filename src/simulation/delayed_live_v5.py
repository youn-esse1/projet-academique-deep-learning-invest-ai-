import argparse
import fcntl
import hashlib
import json
import math
import sqlite3
import time

from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pandas as pd

from src.agents.prediction_v5_agent import PredictionV5Agent

from src.agents.orchestrator_v5 import (
    MultiAgentOrchestratorV5
)

from src.agents.trading_policy_v5 import (
    DELAYED,
    ACTIVE,
    RANKED,
    RANKED_THRESHOLD,
    ranked_config,
    is_policy_signal
)

from src.blockchain.ledger import HashLedger

from src.ingestion.incremental_ingestion import (
    IncrementalMarketDataIngestion
)


ROOT = Path(__file__).resolve().parents[2]

OFFICIAL = ROOT / "results/operational/v5/official"

DB = OFFICIAL / "delayed_live.sqlite3"

MODEL = (
    ROOT / "results/experiments/v5/final_models/"
    "20261127T040641047972Z"
)

START = "2026-11-30"
END = "2026-12-04"

DELAY = pd.Timedelta(minutes=16)

MAX_LATENESS = pd.Timedelta(minutes=21)

RUN_ID = "official_delayed_v5"


def now():
    return pd.Timestamp.now(tz="UTC")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def dumps(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False
    )


# ==========================================
# 1. RECOVER THE ORIGINAL OFFICIAL CAPITAL
# ==========================================

def old_anchor():

    path = OFFICIAL / "state.sqlite3"

    with closing(
        sqlite3.connect(
            path.as_uri() + "?mode=ro",
            uri=True
        )
    ) as db:

        db.row_factory = sqlite3.Row

        config = dict(db.execute("""
            SELECT *
            FROM simulation_config
            WHERE id=1
        """).fetchone())

        rows = [
            dict(row)
            for row in db.execute("""
                SELECT *
                FROM session_commits
                ORDER BY session
            """)
        ]

    require(
        config["policy"] == "CASH"
        and config["ticker"] == "INTC"
        and config["model_run_id"] == MODEL.name
        and config["initial_cash"] == 1000000
        and config["start_session"] == "2026-11-27"
        and config["end_session"] == END,
        "Unexpected legacy configuration"
    )

    require(
        len(rows) == 1
        and rows[0]["session"] == "2026-11-27",
        "Legacy commits changed"
    )

    row = rows[0]

    require(
        row["cash"] == row["equity"] == 1000000
        and row["trade_count"] == 0,
        "Unexpected opening balance"
    )

    root = (OFFICIAL / "ledgers").resolve()

    path = (root / row["ledger_path"]).resolve()

    require(
        root in path.parents,
        "Invalid ledger path"
    )

    require(
        hashlib.sha256(path.read_bytes()).hexdigest()
        == row["ledger_sha256"],
        "Legacy file hash mismatch"
    )

    chain = HashLedger.load_jsonl(path)

    require(
        bool(chain.blocks),
        "Empty legacy ledger"
    )

    return {
        **row,
        "last_block_hash": chain.blocks[-1]["hash"]
    }


# ==========================================
# 2. BLOCKCHAIN RECORDER
# ==========================================

class Recorder:

    mode = "official"
    finalized = False
    run_id = RUN_ID

    def __init__(self, blocks=None):

        self.ledger = HashLedger()

        self.ledger.blocks = (
            [] if blocks is None else blocks
        )

    def append(
        self,
        event_type,
        agent,
        details,
        timestamp=None
    ):

        envelope = {
            "schema_version": "V5",
            "run_id": self.run_id,
            "portfolio_scope": self.mode,
            "agent": agent,
            "data_feed": "SIP_RAW",
            "clock": "delayed_replay",
            "recorded_at_utc": now().isoformat(),
            "payload": details
        }

        # Independent immutable event content
        envelope = json.loads(dumps(envelope))

        return self.ledger.append(
            event_type,
            envelope,
            timestamp=str(
                timestamp or now().isoformat()
            )
        )


# ==========================================
# 3. DURABLE SQLITE BLOCKCHAIN
# ==========================================

def connect(path):

    db = sqlite3.connect(path, timeout=30)

    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")

    with db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS blocks (
                idx INTEGER PRIMARY KEY,
                block_json TEXT NOT NULL
            )
        """)

    return db


def read_chain(db):

    rows = db.execute("""
        SELECT idx, block_json
        FROM blocks
        ORDER BY idx
    """).fetchall()

    blocks = [
        json.loads(raw)
        for _, raw in rows
    ]

    require(
        all(
            idx == i == blocks[i]["index"]
            for i, (idx, _) in enumerate(rows)
        ),
        "Invalid block sequence"
    )

    recorder = Recorder(blocks)

    require(
        recorder.ledger.verify(),
        "Live blockchain integrity failure"
    )

    return recorder


def persist(db, recorder, first):

    blocks = recorder.ledger.blocks

    with db:

        db.execute("BEGIN IMMEDIATE")

        last = db.execute("""
            SELECT idx, block_json
            FROM blocks
            ORDER BY idx DESC
            LIMIT 1
        """).fetchone()

        if first == 0:

            require(
                last is None,
                "Ledger already initialized"
            )

        else:

            require(
                last is not None
                and last[0] == first - 1
                and json.loads(last[1]) == blocks[first - 1],
                "Ledger tail changed"
            )

        db.executemany(
            "INSERT INTO blocks VALUES (?, ?)",
            [
                (b["index"], dumps(b))
                for b in blocks[first:]
            ]
        )


# ==========================================
# 4. PORTFOLIO CHECKPOINT AND RECOVERY
# ==========================================

def state_of(o):

    e = o.execution

    require(
        e.current_bar is None,
        "Cannot checkpoint an open minute"
    )

    pending = o.pending_order

    if pending is not None:

        pending = {
            **pending,
            "signal_time":
                pending["signal_time"].isoformat(),
            "entry_time":
                pending["entry_time"].isoformat()
        }

    return {

        "session":
            e.session.isoformat() if e.session else None,

        "as_of":
            e.as_of.isoformat()
            if e.as_of is not None else None,

        "market_close":
            e.market_close.isoformat()
            if e.market_close is not None else None,

        "initial_capital": e.initial_capital,

        "cash": e.cash,

        "equity": e.equity(),

        "position": e.position,

        "pending_order": pending,

        "trades": e.trades,

        "realized_pnl": e.realized_pnl,

        "peak_equity": e.peak_equity,

        "day_start_equity": e.day_start_equity,

        "max_drawdown": e.max_drawdown,

        "mark_price": e.mark_price
    }


def restore(o, state):

    state = json.loads(dumps(state))

    e = o.execution

    for key in (
        "initial_capital",
        "cash",
        "position",
        "trades",
        "realized_pnl",
        "peak_equity",
        "day_start_equity",
        "max_drawdown",
        "mark_price"
    ):
        setattr(e, key, state[key])

    e.session = (
        date.fromisoformat(state["session"])
        if state["session"] else None
    )

    e.as_of = (
        pd.Timestamp(state["as_of"])
        if state["as_of"] else None
    )

    e.market_close = (
        pd.Timestamp(state["market_close"])
        if state["market_close"] else None
    )

    e.current_bar = None

    pending = state["pending_order"]

    o.pending_order = (
        {
            **pending,
            "signal_time":
                pd.Timestamp(pending["signal_time"]),
            "entry_time":
                pd.Timestamp(pending["entry_time"])
        }
        if pending else None
    )

    cost = (
        e.position["entry_cost"]
        if e.position else 0.0
    )

    require(
        math.isclose(
            e.cash,
            e.initial_capital + e.realized_pnl - cost,
            rel_tol=0,
            abs_tol=1e-6
        ),
        "Invalid recovered cash"
    )

    require(
        math.isclose(
            e.equity(),
            state["equity"],
            rel_tol=0,
            abs_tol=1e-6
        ),
        "Invalid recovered equity"
    )


def make_orchestrator(predictor, recorder, policy):

    predictor.model_run_id = MODEL.name

    return MultiAgentOrchestratorV5(
        MODEL,
        mode="official",
        prediction_agent=predictor,
        ledger_recorder=recorder,
        policy=policy
    )


# ==========================================
# 5. PROCESS ONE MARKET MINUTE
# ==========================================

def apply_minute(
    db,
    recorder,
    o,
    bar,
    features=None,
    skip_reason=None
):

    t = pd.Timestamp(bar.timestamp)

    close_time = t + pd.Timedelta(minutes=1)

    first = len(recorder.ledger.blocks)

    recorder.append(
        "MARKET_OPEN",
        "market_data",
        {"open": float(bar.open)},
        t.isoformat()
    )

    o.on_minute_open(
        t,
        float(bar.open)
    )

    recorder.append(
        "MARKET_MINUTE",
        "market_data",
        {
            "timestamp": t.isoformat(),
            **{
                key: float(getattr(bar, key))
                for key in (
                    "open", "high", "low", "close", "volume"
                )
            }
        },
        close_time.isoformat()
    )

    o.on_minute_close(
        t,
        float(bar.high),
        float(bar.low),
        float(bar.close)
    )

    # The prediction receives only completed past bars

    if features is not None:

        history = features.loc[
            features["bar_end"] <= close_time
        ].copy()

        result = o.on_signal(history, close_time)

        if result.get("status") == "SKIPPED":

            recorder.append(
                "SIGNAL_SKIPPED",
                "orchestrator",
                result,
                close_time.isoformat()
            )

    elif skip_reason:

        recorder.append(
            "SIGNAL_SKIPPED",
            "orchestrator",
            {"reason": skip_reason},
            close_time.isoformat()
        )

    if close_time == o.execution.market_close:

        require(
            o.execution.position is None
            and o.pending_order is None,
            "Unclosed position at session end"
        )

        recorder.append(
            "SESSION_CLOSED",
            "execution",
            o.execution.report(),
            close_time.isoformat()
        )

    state = state_of(o)

    recorder.append(
        "MINUTE_CHECKPOINT",
        "execution",
        {"state": state},
        close_time.isoformat()
    )

    # All events and the portfolio checkpoint
    # are committed together.

    persist(db, recorder, first)

    o.events.clear()

    return state


# ==========================================
# 6. DELAYED SIP MARKET DATA
# ==========================================

def load_prefix(pipeline, session, cutoff):

    expected = pipeline.calendar.expected_minutes(
        session
    )

    expected = expected[expected < cutoff]

    def read():

        try:
            frame = pipeline.minute_store.load_session(
                session
            )

        except FileNotFoundError:
            return pd.DataFrame()

        if frame.empty:
            return frame

        frame = frame.copy()

        frame["timestamp"] = pd.to_datetime(
            frame["timestamp"],
            utc=True
        )

        return frame.loc[
            frame["timestamp"] < cutoff
        ].sort_values("timestamp")

    def complete(frame):

        return (
            not frame.empty
            and list(frame["timestamp"]) == list(expected)
        )

    minutes = read()

    if not complete(minutes):

        pipeline.run_once(as_of=cutoff)

        minutes = read()

    require(
        complete(minutes),
        f"Incomplete SIP prefix for {session} at {cutoff}"
    )

    return minutes


def build_features(pipeline, session, cutoff):

    bars = pipeline.aggregator.aggregate_session(
        session,
        as_of=cutoff,
        persist=False
    )

    daily = pipeline.daily_store.refresh_for_session(
        session,
        as_of=cutoff
    )

    features = pipeline.feature_engine.build_session(
        bars,
        daily,
        as_of=cutoff
    )

    require(
        not features["bar_end"].duplicated().any()
        and features["bar_end"].is_monotonic_increasing
        and bool((features["bar_end"] <= cutoff).all()),
        "Invalid feature timestamps"
    )

    return features


def session_names(pipeline, activated):

    first = max(
        START,
        activated.tz_convert(
            "America/New_York"
        ).date().isoformat()
    )

    if first > END:
        return []

    schedule = pipeline.calendar.calendar.schedule(
        start_date=first,
        end_date=END
    )

    return [
        x.date().isoformat()
        for x in schedule.index
    ]


# ==========================================
# 7. REAL DATA DIAGNOSTIC
# ==========================================

def check(pipeline, predictor, policy=DELAYED):

    session = now().tz_convert(
        "America/New_York"
    ).date().isoformat()

    market = pipeline.calendar.get_session(session)

    require(
        market is not None,
        "No trading session today"
    )

    cutoff = min(
        market["market_close"],
        (now() - DELAY).floor("min")
    )

    require(
        cutoff > market["market_open"],
        "No completed delayed session minutes"
    )

    minutes = load_prefix(
        pipeline,
        session,
        cutoff
    )

    print(
        "SIP prefix:",
        len(minutes),
        "last:",
        minutes["timestamp"].iloc[-1]
    )

    signals = list(pd.date_range(
        market["market_open"] + pd.Timedelta(minutes=150),
        min(
            cutoff,
            market["market_close"] - pd.Timedelta(minutes=60)
        ),
        freq="5min" if policy == RANKED else "30min"
    ))

    if signals:

        features = build_features(
            pipeline,
            session,
            cutoff
        )

        signal = signals[-1]

        print(
            "Diagnostic prediction only (not a trade):",
            signal
        )

        prediction = predictor.predict(
            features.loc[
                features["bar_end"] <= signal
            ],
            signal
        )

        print(json.dumps(prediction, indent=2))

    else:

        print("Waiting for first eligible signal")

    print("DELAYED DATA CHECK: PASSED")


# ==========================================
# 8. CONTINUOUS TRADING LOOP
# ==========================================



TRANSITIONS = (
    (DELAYED, ACTIVE),
    (ACTIVE, DELAYED)
)


def allowed_transition(policy, target, transition_count):
    if target == RANKED:
        # Only a prospective switch from the current legacy policy.
        return policy in (DELAYED, ACTIVE) and 0 <= transition_count <= 2
    return (
        transition_count < len(TRANSITIONS)
        and (policy, target) == TRANSITIONS[transition_count]
    )


def current_policy(blocks):

    require(
        bool(blocks)
        and blocks[0]["event_type"] == "CONTINUATION_STARTED",
        "Invalid continuation"
    )

    meta = blocks[0]["details"]["payload"]

    policy = meta["policy"]
    activated = pd.Timestamp(meta["activation_utc"])

    transition_count = 0

    for i, block in enumerate(blocks[1:], 1):

        if block["event_type"] != "POLICY_CHANGED":
            continue

        change = block["details"]["payload"]
        previous = blocks[i - 1]

        require(
            allowed_transition(policy, change["to_policy"], transition_count)
            and change["from_policy"] == policy
            and (
                previous["event_type"] == "MINUTE_CHECKPOINT"
                or (
                    change["to_policy"] == RANKED
                    and previous["event_type"] == "POLICY_CHANGED"
                    and change["effective_session"]
                        == previous["details"]["payload"]["effective_session"]
                    and change["effective_market_open"]
                        == previous["details"]["payload"]["effective_market_open"]
                )
            )
            and change["state"] == previous["details"]["payload"]["state"],
            "Invalid policy transition"
        )

        if change["to_policy"] == RANKED:
            require(
                change.get("ranked_config") == ranked_config(),
                "Ranked policy configuration mismatch"
            )

        state = change["state"]

        at = pd.Timestamp(change["activation_utc"])

        opening = pd.Timestamp(
            change["effective_market_open"]
        )

        require(
            state["position"] is None
            and state["pending_order"] is None
            and state["as_of"] == state["market_close"]
            and change["effective_session"] > state["session"]
            and activated < at
            and pd.Timestamp(state["as_of"]) <= at < opening,
            "Invalid policy timing or portfolio"
        )

        policy = change["to_policy"]
        activated = at
        transition_count += 1

    return policy, activated


def activate_policy(pipeline, anchor, target):

    require(
        DB.is_file(),
        "Continuation database missing"
    )

    with closing(connect(DB)) as db:

        recorder = read_chain(db)
        blocks = recorder.ledger.blocks

        policy, activated = current_policy(blocks)

        metadata = blocks[0]["details"]["payload"]

        require(
            metadata["previous_commit"] == anchor
            and metadata["model_run_id"] == MODEL.name
            and metadata["end_session"] == END,
            "Invalid anchor or model"
        )

        transition_count = sum(
            b["event_type"] == "POLICY_CHANGED"
            for b in blocks
        )

        require(
            allowed_transition(policy, target, transition_count),
            "Unauthorized policy transition"
        )

        require(
            blocks[-1]["event_type"] == "MINUTE_CHECKPOINT"
            or (
                target == RANKED
                and blocks[-1]["event_type"] == "POLICY_CHANGED"
            ),
            "Missing last checkpoint or validated policy transition"
        )

        state = blocks[-1]["details"]["payload"]["state"]

        require(
            state["position"] is None
            and state["pending_order"] is None
            and state["as_of"] == state["market_close"]
            and math.isclose(
                state["cash"],
                state["equity"],
                abs_tol=1e-6,
                rel_tol=0
            ),
            "Finish session and close positions first"
        )

        sessions = session_names(
            pipeline,
            pd.Timestamp(metadata["activation_utc"])
        )

        require(
            state["session"] in sessions[:-1],
            "No remaining session"
        )

        next_session = sessions[
            sessions.index(state["session"]) + 1
        ]

        opening = pipeline.calendar.get_session(
            next_session
        )["market_open"]

        at = now()

        require(
            activated < at
            and pd.Timestamp(state["as_of"]) <= at < opening,
            "Next market already opened: do not backdate"
        )

        backup = Path("backups") / (
            "delayed_before_policy_change_"
            + at.strftime("%Y%m%d_%H%M%S_%f")
            + ".sqlite3"
        )

        backup.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        require(
            not backup.exists(),
            "Backup already exists"
        )

        with closing(sqlite3.connect(backup)) as dst:

            db.backup(dst)

            require(
                dst.execute(
                    "PRAGMA integrity_check"
                ).fetchone()[0] == "ok",
                "Backup integrity failure"
            )

        first = len(blocks)

        recorder.append(
            "POLICY_CHANGED",
            "orchestrator",
            {
                "from_policy": policy,

                "to_policy": target,

                "activation_utc": at.isoformat(),

                "effective_session": next_session,

                "effective_market_open": opening.isoformat(),

                "reason":
                    (
                    "EXPERIMENTAL_MARKET_EXPOSURE_NOT_VALIDATED_PROFITABLE"
                    if target == ACTIVE
                    else (
                        "EXPERIMENTAL_RANKED_FIXED_NOT_VALIDATED_PROFITABLE"
                        if target == RANKED
                        else "MULTI_OPPORTUNITY_POSITIVE_NET_RETURN"
                    )
                ),

                **({"ranked_config": ranked_config()} if target == RANKED else {}),
                "state": state
            },
            at.isoformat()
        )

        require(
            current_policy(blocks) == (target, at)
            and recorder.ledger.verify(),
            "Transition validation failed"
        )

        persist(db, recorder, first)

        require(
            current_policy(
                read_chain(db).ledger.blocks
            ) == (target, at),
            "Transition verification failed"
        )

        print("Previous policy:", policy)
        print("Current policy:", target)
        print("Effective session:", next_session)
        print("Capital preserved:", state["cash"])
        print("Blockchain blocks:", len(blocks))
        print("Backup:", backup)
        print("POLICY TRANSITION: PASSED")


def run(pipeline, predictor, anchor, policy):

    with closing(connect(DB)) as db:

        recorder = read_chain(db)

        o = make_orchestrator(
            predictor,
            recorder,
            policy
        )

        blocks = recorder.ledger.blocks

        if not blocks:

            require(policy != RANKED, "Ranked policy requires an explicit transition")
            activated = now()
            policy_activated = activated

            require(
                bool(session_names(pipeline, activated)),
                "Campaign period ended"
            )

            require(
                activated <
                pipeline.calendar.get_session(END)["market_close"],
                "Campaign already closed"
            )

            o.execution.cash = float(anchor["cash"])

            metadata = {

                "activation_utc": activated.isoformat(),

                "policy": policy,

                "model_run_id": MODEL.name,

                "previous_commit": anchor,

                "state": state_of(o),

                "end_session": END
            }

            recorder.append(
                "CONTINUATION_STARTED",
                "orchestrator",
                metadata,
                activated.isoformat()
            )

            persist(db, recorder, 0)

        else:

            require(
                blocks[0]["event_type"]
                == "CONTINUATION_STARTED",
                "Invalid live anchor"
            )

            metadata = blocks[0]["details"]["payload"]

            effective_policy, policy_activated = current_policy(
                blocks
            )

            require(
                metadata["previous_commit"] == anchor
                and effective_policy == policy
                and metadata["model_run_id"] == MODEL.name
                and metadata["end_session"] == END,
                "Continuation configuration mismatch"
            )

            activated = pd.Timestamp(
                metadata["activation_utc"]
            )

            require(
                blocks[-1]["event_type"] in (
                    "CONTINUATION_STARTED",
                    "MINUTE_CHECKPOINT",
                    "POLICY_CHANGED"
                ),
                "Incomplete checkpoint"
            )

            restore(
                o,
                blocks[-1]["details"]["payload"]["state"]
            )

        sessions = session_names(pipeline, activated)

        require(bool(sessions), "No campaign sessions")

        print(
            "Activation UTC:", activated,
            "| Policy:", policy,
            "| Capital:", o.execution.cash,
            flush=True
        )

        while True:

            cutoff_now = (
                now() - DELAY
            ).floor("min")

            for session in sessions:

                e = o.execution

                market = pipeline.calendar.get_session(
                    session
                )

                opening = market["market_open"]

                closing_time = market["market_close"]

                current_session = (
                    e.session.isoformat()
                    if e.session else None
                )

                if current_session and session < current_session:
                    continue

                start = (
                    e.as_of
                    if current_session == session
                    else opening
                )

                cutoff = min(
                    cutoff_now,
                    closing_time
                )

                if start >= closing_time:
                    continue

                if cutoff <= start:
                    break

                try:

                    minutes = load_prefix(
                        pipeline,
                        session,
                        cutoff
                    )

                    due = [
                        signal
                        for signal in pd.date_range(
                            start + pd.Timedelta(minutes=1),
                            cutoff,
                            freq="1min"
                        )
                        if is_policy_signal(policy, signal)
                        and signal >= policy_activated
                        and now() <= signal + MAX_LATENESS
                    ]

                    features = (
                        build_features(
                            pipeline,
                            session,
                            cutoff
                        )
                        if due else None
                    )

                except Exception as error:

                    print(
                        "DATA WAIT:",
                        type(error).__name__,
                        str(error),
                        flush=True
                    )

                    break

                new_minutes = minutes.loc[
                    minutes["timestamp"] >= start
                ]

                for bar in new_minutes.itertuples(index=False):

                    signal = (
                        pd.Timestamp(bar.timestamp)
                        + pd.Timedelta(minutes=1)
                    )

                    on_grid = is_policy_signal(policy, signal)

                    ready = (
                        on_grid
                        and signal >= policy_activated
                        and now() <= signal + MAX_LATENESS
                        and features is not None
                    )

                    reason = (
                        "BEFORE_ACTIVATION"
                        if signal < policy_activated
                        else "STALE_OR_UNAVAILABLE"
                    ) if on_grid and not ready else None

                    state = apply_minute(
                        db,
                        recorder,
                        o,
                        bar,
                        features if ready else None,
                        reason
                    )

                print(
                    "Market as-of:", state["as_of"],
                    "| equity:", round(state["equity"], 2),
                    "| trades:", len(state["trades"]),
                    "| blocks:", len(blocks),
                    flush=True
                )

                if cutoff < closing_time:
                    break

            if (
                o.execution.session
                and o.execution.session.isoformat() == END
                and o.execution.as_of == o.execution.market_close
            ):

                print("CAMPAIGN_COMPLETE", flush=True)

                return

            time.sleep(30)


# ==========================================
# 9. SYNTHETIC RECOVERY TEST
# ==========================================

def self_test():

    class PredictorFixture:

        def predict(self, features, signal_time):

            forecasts = {}

            for horizon in (15, 30, 60):

                r, p = (
                    (0.01, 0.8)
                    if horizon == 15
                    else (-0.003, 0.3)
                )

                forecasts[str(horizon)] = {

                    "predicted_net_return": r,

                    "profit_probability": p,

                    "models": {
                        model: {
                            "net_return": r,
                            "probability": p
                        }
                        for model in ("TCN", "GRU")
                    }
                }

            return {

                "ticker": "INTC",

                "model_version": "V5",

                "model_run_id": MODEL.name,

                "signal_time": signal_time.isoformat(),

                "session": signal_time.tz_convert(
                    "America/New_York"
                ).date().isoformat(),

                "predictions": forecasts
            }

    signal = pd.Timestamp(
        "2026-11-30T17:00:00Z"
    )

    def bar(t, price=50.0):

        return SimpleNamespace(
            timestamp=t,
            open=price,
            high=price + 0.1,
            low=price - 0.1,
            close=price,
            volume=10000
        )

    with TemporaryDirectory() as tmp, closing(
        connect(Path(tmp) / "test.sqlite3")
    ) as db:

        rec = read_chain(db)

        o = make_orchestrator(
            PredictorFixture(),
            rec,
            DELAYED
        )

        rec.append(
            "CONTINUATION_STARTED",
            "orchestrator",
            {"state": state_of(o)}
        )

        persist(db, rec, 0)

        apply_minute(
            db,
            rec,
            o,
            bar(signal - pd.Timedelta(minutes=1)),
            pd.DataFrame({"bar_end": [signal]})
        )

        require(
            o.pending_order is not None,
            "Missing pending order"
        )

        def restart():

            rec = read_chain(db)

            o = make_orchestrator(
                PredictorFixture(),
                rec,
                DELAYED
            )

            restore(
                o,
                rec.ledger.blocks[-1]["details"]["payload"]["state"]
            )

            return rec, o

        rec, o = restart()

        require(
            o.pending_order is not None,
            "Pending order recovery failed"
        )

        apply_minute(
            db, rec, o, bar(signal)
        )

        apply_minute(
            db,
            rec,
            o,
            bar(signal + pd.Timedelta(minutes=1))
        )

        require(
            o.execution.position is not None,
            "BUY failed"
        )

        rec, o = restart()

        require(
            o.execution.position is not None,
            "Position recovery failed"
        )

        for offset in range(2, 15):

            apply_minute(
                db,
                rec,
                o,
                bar(
                    signal + pd.Timedelta(minutes=offset),
                    51.0 if offset == 14 else 50.0
                )
            )

        rec, o = restart()

        require(
            o.execution.position is None
            and len(o.execution.trades) == 1,
            "SELL failed"
        )

        require(
            o.execution.cash > 1000000,
            "Synthetic PnL check failed"
        )

        trades = [
            block["details"]["payload"]["side"]
            for block in rec.ledger.blocks
            if block["event_type"] == "PAPER_TRADE"
        ]

        require(
            trades == ["BUY", "SELL"],
            "Unexpected transaction history"
        )

        print(
            "Pending order, BUY, restart, SELL, cash, "
            "blockchain: PASSED"
        )

        print("SELF TEST: PASSED (synthetic only)")


# ==========================================
# 10. CLI
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--self-test",
        action="store_true"
    )

    group.add_argument(
        "--check",
        action="store_true"
    )

    group.add_argument(
        "--run",
        action="store_true"
    )

    group.add_argument(
        "--activate-active",
        action="store_true"
    )

    group.add_argument(
        "--activate-opportunities",
        action="store_true"
    )

    group.add_argument(
        "--self-test-ranked",
        action="store_true"
    )

    group.add_argument(
        "--activate-ranked",
        action="store_true"
    )

    parser.add_argument(
        "--policy",
        choices=(DELAYED, ACTIVE, RANKED),
        default=DELAYED
    )

    args = parser.parse_args()

    require(
        Path.cwd().resolve() == ROOT,
        "Run from project root"
    )

    if args.self_test_ranked:
        from src.simulation.test_ranked_fixed_v1 import run_test
        run_test()
        return

    if args.self_test:

        self_test()

        return

    with (OFFICIAL / "simulation.lock").open("a") as lock:

        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        anchor = old_anchor()

        pipeline = IncrementalMarketDataIngestion()

        if args.activate_active or args.activate_opportunities or args.activate_ranked:

            target = (
                RANKED if args.activate_ranked
                else ACTIVE if args.activate_active
                else DELAYED
            )

            activate_policy(pipeline, anchor, target)
            return

        predictor = PredictionV5Agent(MODEL)

        predictor.model_run_id = MODEL.name

        if args.check:

            check(pipeline, predictor, args.policy)

        else:

            run(
                pipeline,
                predictor,
                anchor,
                args.policy
            )


if __name__ == "__main__":
    main()

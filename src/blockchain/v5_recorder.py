
import hashlib
import json
import re

from datetime import datetime, timezone
from pathlib import Path

from src.blockchain.ledger import HashLedger


class V5LedgerRecorder:

    EVENT_TYPES = {
        "MARKET_DATA_RECEIVED",
        "PREDICTION",
        "PREDICTION_UNAVAILABLE",
        "STRATEGY_DECISION",
        "RISK_DECISION",
        "ORDER_SUBMITTED",
        "ORDER_REJECTED",
        "ORDER_EXPIRED",
        "PAPER_TRADE",
        "PORTFOLIO_MARK",
        "STOP_LOSS_TRIGGERED",
        "REPLAY_SUMMARY"
    }

    AGENTS = {
        "market_data",
        "prediction",
        "strategy",
        "risk",
        "execution",
        "orchestrator"
    }

    def __init__(
        self,
        run_id,
        mode,
        output_root="results/experiments/v5/blockchain"
    ):

        if mode not in ["official", "demo"]:
            raise ValueError("Invalid portfolio scope")

        if not isinstance(run_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}",
            run_id
        ):
            raise ValueError("Invalid run ID")

        self.run_id = run_id

        self.mode = mode

        self.output_root = Path(output_root).resolve()

        self.run_dir = self.output_root / run_id

        # Explicit protection against the V4 history directory

        v4_dir = Path(
            "results/experiments/tcn_v4_full_validation_blockchain"
        ).resolve()

        if self.run_dir == v4_dir or v4_dir in self.run_dir.parents:
            raise ValueError("V4 directory cannot be used")

        # Never reuse an existing run directory

        self.run_dir.mkdir(
            parents=True,
            exist_ok=False
        )

        self.ledger_path = (
            self.run_dir / f"ledger_v5_{run_id}.jsonl"
        )

        self.ledger = HashLedger()

        self.finalized = False

    # 1. Normalize event timestamps

    @staticmethod
    def normalize_timestamp(timestamp):

        if timestamp is None:
            return None

        if isinstance(timestamp, str):

            timestamp = datetime.fromisoformat(
                timestamp.replace("Z", "+00:00")
            )

        if not isinstance(timestamp, datetime):
            raise TypeError("Invalid timestamp type")

        if (
            timestamp.tzinfo is None
            or timestamp.utcoffset() is None
        ):
            raise ValueError(
                "Timezone-aware timestamp required"
            )

        return timestamp.astimezone(
            timezone.utc
        ).isoformat()

    # 2. Append an event

    def append(
        self,
        event_type,
        agent,
        details,
        timestamp=None
    ):

        if self.finalized:
            raise RuntimeError("Ledger already finalized")

        if event_type not in self.EVENT_TYPES:
            raise ValueError("Unsupported event type")

        if agent not in self.AGENTS:
            raise ValueError("Unsupported agent")

        if not isinstance(details, dict):
            raise TypeError("Event details must be a dictionary")

        # Reject NaN, Infinity and non-JSON objects

        json.dumps(
            details,
            allow_nan=False
        )

        event_timestamp = self.normalize_timestamp(
            timestamp
        )

        envelope = {

            "schema_version": "V5",

            "run_id": self.run_id,

            "portfolio_scope": self.mode,

            "agent": agent,

            "payload": details
        }

        block = self.ledger.append(
            event_type,
            envelope,
            timestamp=event_timestamp
        )

        return block

    # 3. Verify chain and metadata

    def verify(self):

        if not self.ledger.verify():
            return False

        for block in self.ledger.blocks:

            details = block.get("details", {})

            if details.get("schema_version") != "V5":
                return False

            if details.get("run_id") != self.run_id:
                return False

            if details.get("portfolio_scope") != self.mode:
                return False

            if details.get("agent") not in self.AGENTS:
                return False

            if block["event_type"] not in self.EVENT_TYPES:
                return False

        return True

    # 4. Finalize and persist the ledger

    def finalize(self, summary=None, timestamp=None):

        if self.finalized:
            raise RuntimeError("Ledger already finalized")

        if summary is not None:

            self.append(
                event_type="REPLAY_SUMMARY",
                agent="orchestrator",
                details=summary,
                timestamp=timestamp
            )

        if not self.verify():
            raise RuntimeError("In-memory ledger verification failed")

        # Original HashLedger uses exclusive file creation

        saved_path = self.ledger.save_jsonl(
            self.ledger_path
        )

        # Reload and verify persisted chain

        loaded = HashLedger.load_jsonl(
            saved_path
        )

        if not loaded.verify():
            raise RuntimeError(
                "Persisted ledger verification failed"
            )

        with saved_path.open("rb") as file:

            digest = hashlib.file_digest(
                file,
                "sha256"
            ).hexdigest()

        self.finalized = True

        return {

            "status": "FINALIZED",

            "run_id": self.run_id,

            "portfolio_scope": self.mode,

            "path": str(saved_path),

            "blocks": len(loaded.blocks),

            "valid": loaded.verify(),

            "sha256": digest
        }

    # 5. Current ledger information

    def snapshot(self):

        return {

            "run_id": self.run_id,

            "portfolio_scope": self.mode,

            "blocks": len(self.ledger.blocks),

            "valid": self.verify(),

            "finalized": self.finalized
        }

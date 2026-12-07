"""One-session, audited daily-close fallback for Invest AI V5 (2026-12-04).
Run from the project root. Does not change the canonical Yahoo cache on fallback,
source files, model weights, policy, or historical ledger. The ordinary runner
continues to write its official ledger during --run.
"""
import argparse
import fcntl
import hashlib
import json
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SESSION = "2026-12-04"
PREVIOUS = pd.Timestamp("2026-12-03")
OVERLAP = pd.Timestamp("2026-12-02")
POLICY = "ranked_fixed_v1"
REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()



# Session-specific exception: precisely the December 2 revisions observed
# in the user's diagnostic. No global change to the daily-store tolerance.
ROUNDING_ATOL = 0.0001
OHLC = ["open", "high", "low", "close"]
KNOWN_OPEN_STORED = 60.799999237060547
KNOWN_OPEN_YAHOO = 60.819999694824219
KNOWN_VOLUME_STORED = 88666176
KNOWN_VOLUME_YAHOO = 92942800


def overlap_report(existing, incoming):
    return {
        c: {
            "stored": float(existing.loc[OVERLAP, c]),
            "yahoo": float(incoming.loc[OVERLAP, c]),
            "delta": float(incoming.loc[OVERLAP, c] - existing.loc[OVERLAP, c]),
        }
        for c in [*OHLC, "adj_close", "volume", "dividends", "stock_splits"]
    }


def verify_final_overlap(original_verify, store, existing, incoming):
    try:
        original_verify(store, existing, incoming)
        return None
    except ValueError as exc:
        if (str(exc) != "Yahoo price or corporate action revision detected"
                and not str(exc).startswith("Yahoo volume revision exceeds 1%:")):
            raise
        common = existing.index.intersection(incoming.index)
        if (existing.index.max() != OVERLAP or list(common) != [OVERLAP]
                or list(incoming.index) != [OVERLAP, PREVIOUS]):
            raise
        report = overlap_report(existing, incoming)
        print("\nFINAL DAILY OVERLAP DIAGNOSTIC:", flush=True)
        for col, values in report.items():
            print(f"{col:12s} stored={values['stored']:.17g} "
                  f"yahoo={values['yahoo']:.17g} delta={values['delta']:+.12g}", flush=True)
        a = existing.loc[[OVERLAP], OHLC].to_numpy(dtype=float)
        b = incoming.loc[[OVERLAP], OHLC].to_numpy(dtype=float)
        require(np.isfinite(a).all() and np.isfinite(b).all()
                and (a > 0).all() and (b > 0).all(), "Invalid overlap prices")
        require((np.abs(a[:, 1:] - b[:, 1:]) <= ROUNDING_ATOL).all(),
                "FINAL OVERLAP REFUSED: unapproved high/low/close revision")
        known_open = (
            abs(report["open"]["stored"] - KNOWN_OPEN_STORED) <= ROUNDING_ATOL
            and abs(report["open"]["yahoo"] - KNOWN_OPEN_YAHOO) <= ROUNDING_ATOL
        )
        require(abs(report["open"]["delta"]) <= ROUNDING_ATOL or known_open,
                "FINAL OVERLAP REFUSED: unapproved open revision")
        known_volume = (
            report["volume"]["stored"] == KNOWN_VOLUME_STORED
            and report["volume"]["yahoo"] == KNOWN_VOLUME_YAHOO
        )
        # Comparison-only copy. Original history and newly fetched data stay intact.
        comparison = incoming.copy(deep=True)
        comparison.loc[[OVERLAP], OHLC] = existing.loc[[OVERLAP], OHLC].to_numpy()
        if known_volume:
            comparison.loc[OVERLAP, "volume"] = existing.loc[OVERLAP, "volume"]
        # All other original checks still apply, including corporate actions,
        # finite/positive volumes and the ordinary 1% volume tolerance.
        original_verify(store, existing, comparison)
        accepted = {
            "overlap_date": str(OVERLAP.date()),
            "known_open_revision": bool(known_open),
            "known_volume_revision": bool(known_volume),
            "rounding_tolerance_usd": ROUNDING_ATOL,
            "comparison": report,
            "historical_values_preserved": True,
        }
        print("FINAL OVERLAP REVISION ACCEPTED: known open =", known_open,
              "| known volume =", known_volume, "| stored history preserved", flush=True)
        return accepted


def build_context(store, raw, minutes, expected):
    """Repair exactly two missing cells in the requested Yahoo daily row."""
    existing = store.load()
    require(existing.index.max() == OVERLAP, "Unexpected daily cache end")
    require(len(raw.columns) == len(REQUIRED_COLUMNS) and set(raw.columns) == set(REQUIRED_COLUMNS),
            "Unexpected Yahoo columns")
    raw = raw.copy()
    dates = pd.DatetimeIndex(raw.index)
    if dates.tz is not None:
        dates = dates.tz_convert(store.TIMEZONE).tz_localize(None)
    dates = dates.normalize()
    require(list(dates) == [OVERLAP, PREVIOUS], "Unexpected Yahoo dates/order")
    raw = raw.apply(pd.to_numeric, errors="raise")
    target = raw.index[1]
    require(set(raw.columns[raw.loc[target].isna()]) == {"Close", "Adj Close"},
            "Fallback allowed only for missing Close and Adj Close on 2026-12-03")
    require(not raw.iloc[0].isna().any(), "Incomplete overlapping Yahoo row")
    require(float(raw.loc[target, "Dividends"]) == 0 and
            float(raw.loc[target, "Stock Splits"]) == 0, "Corporate action: fallback refused")

    bars = minutes.copy()
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
    bars = bars.sort_values("timestamp")
    expected = pd.DatetimeIndex(expected)
    require(len(expected) == 390 and list(bars["timestamp"]) == list(expected),
            "Incomplete SIP regular session")
    prices = bars[["open", "high", "low", "close"]].to_numpy(dtype=float)
    require(np.isfinite(prices).all() and (prices > 0).all(), "Invalid SIP prices")
    require((bars["high"] >= bars[["open", "low", "close"]].max(axis=1)).all() and
            (bars["low"] <= bars[["open", "high", "close"]].min(axis=1)).all(), "Invalid SIP OHLC")
    volume = bars["volume"].to_numpy(dtype=float)
    require(np.isfinite(volume).all() and (volume >= 0).all(), "Invalid SIP volume")
    close = float(bars["close"].iloc[-1])
    require(float(raw.loc[target, "Low"]) <= close <= float(raw.loc[target, "High"]),
            "SIP close outside Yahoo daily range")
    original = {c: (None if pd.isna(v) else float(v)) for c, v in raw.loc[target].items()}
    raw.loc[target, "Close"] = close
    raw.loc[target, "Adj Close"] = close
    incoming = store.normalize(raw)
    store.verify_overlap(existing, incoming)
    require(PREVIOUS in incoming.index and incoming.loc[PREVIOUS, "stock_splits"] == 0,
            "Invalid new context")
    history = pd.concat([existing, incoming.loc[[PREVIOUS]]]).sort_index()
    require(not history.index.has_duplicates and history.index.max() == PREVIOUS,
            "Invalid combined daily context")
    require(np.array_equal(history.loc[existing.index, existing.columns].to_numpy(dtype=float),
                           existing.to_numpy(dtype=float)), "Historical daily values changed")
    result = history.reset_index()
    audit = {
        "session": SESSION, "daily_date": str(PREVIOUS.date()), "policy": POLICY,
        "source": "YAHOO_DAILY_WITH_SIP_RTH_CLOSE_PROXY",
        "original_yahoo_row": original,
        "completed_row": {c: float(v) for c, v in incoming.loc[PREVIOUS].items()},
        "close_source": "last complete SIP regular-session minute close",
        "adj_close_source": "SIP close proxy, not verified Yahoo adjusted close; unused by V5",
        "sip_minutes": len(bars), "sip_last_minute_utc": bars["timestamp"].iloc[-1].isoformat(),
        "sip_close": close, "sip_volume": float(volume.sum()),
        "sip_ohlcv_sha256": sha(bars[["timestamp", "open", "high", "low", "close", "volume"]].to_csv(index=False).encode()),
        "overlap_rounding_tolerance_usd": ROUNDING_ATOL,
        "overlap_exception": "2026-12-02_known_open_and_volume_revision_only",
        "overlap_comparison": overlap_report(existing, incoming),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return result, audit


def save_snapshot(root, result, audit):
    require(not root.exists(), "Fallback snapshot already exists")
    root.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".daily_context_", dir=root.parent))
    try:
        content = result.to_csv(index=False).encode("utf-8")
        (tmp / "context.csv").write_bytes(content)
        audit = {**audit, "context_sha256": sha(content)}
        (tmp / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        tmp.rename(root)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    print("DAILY FALLBACK AUDIT:", root, flush=True)


def load_snapshot(store, root):
    audit = json.loads((root / "audit.json").read_text(encoding="utf-8"))
    content = (root / "context.csv").read_bytes()
    require(audit["session"] == SESSION and audit["policy"] == POLICY and
            audit["source"] == "YAHOO_DAILY_WITH_SIP_RTH_CLOSE_PROXY" and
            audit["context_sha256"] == sha(content), "Invalid fallback snapshot")
    history = store.normalize(pd.read_csv(root / "context.csv", float_precision="round_trip"))
    require(history.index.max() == PREVIOUS and float(history.loc[PREVIOUS, "close"]) == audit["sip_close"],
            "Invalid frozen fallback context")
    print("DAILY FALLBACK: using frozen audited context", root, flush=True)
    return history.reset_index()


def install_wrapper(live, probe, mode):
    cls = type(probe.daily_store)
    original = cls.refresh_for_session
    original_verify = cls.verify_overlap
    frozen = None

    root = Path(live.OFFICIAL) / "daily_context_audit"

    def verify_overlap(self, existing, incoming):
        accepted = verify_final_overlap(original_verify, self, existing, incoming)
        if accepted is not None:
            root.mkdir(parents=True, exist_ok=True)
            path = root / ("2026-12-04_overlap_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
            with path.open("x", encoding="utf-8") as f:
                json.dump({**accepted, "session": SESSION, "mode": mode,
                           "created_at_utc": datetime.now(timezone.utc).isoformat()}, f, indent=2)
            print("FINAL OVERLAP AUDIT:", path, flush=True)

    run_snapshot = root / "2026-12-04_run"

    def refresh(self, session, as_of=None):
        nonlocal frozen
        if str(session) != SESSION:
            return original(self, session, as_of=as_of)
        require(self.previous_session(session, as_of) == PREVIOUS, "Unexpected daily context date")
        if frozen is not None:
            return frozen.copy(deep=True)
        if mode == "run" and run_snapshot.exists():
            frozen = load_snapshot(self, run_snapshot)
            return frozen.copy(deep=True)
        try:
            result = original(self, session, as_of=as_of)
            return result
        except ValueError as exc:
            if str(exc) != "Non-finite daily values":
                raise
        # Re-fetch and verify the precise missing-data pattern, rather than
        # treating arbitrary normalization failures as permission to repair.
        raw = self.fetch("2026-12-02", "2026-12-04")
        try:
            self.normalize(raw)
        except ValueError as exc:
            if str(exc) != "Non-finite daily values":
                raise
        else:
            # Yahoo has recovered; use its normal, strict refresh.
            return original(self, session, as_of=as_of)
        market = probe.calendar.get_session(str(PREVIOUS.date()))
        cutoff = market["market_close"]
        require(as_of is not None and pd.Timestamp(as_of) >= pd.Timestamp(cutoff),
                "Previous SIP session not yet closed")
        expected = probe.calendar.expected_minutes(str(PREVIOUS.date()))
        # Only use locally stored SIP bars; no fallback to a different feed.
        minutes = probe.minute_store.load_session(str(PREVIOUS.date()))
        result, audit = build_context(self, raw, minutes, expected)
        audit["mode"] = mode
        destination = run_snapshot if mode == "run" else root / ("2026-12-04_preflight_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        save_snapshot(destination, result, audit)
        frozen = result
        print("DAILY FALLBACK ACTIVE:", audit["source"], "| Close:", audit["sip_close"],
              "| Yahoo volume preserved | Canonical cache not modified", flush=True)
        return frozen.copy(deep=True)

    cls.verify_overlap = verify_overlap
    cls.refresh_for_session = refresh


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--run", action="store_true")
    args = ap.parse_args()
    # Import only here; the context reconstruction can be tested independently.
    from src.simulation import delayed_live_v5 as live
    probe = live.IncrementalMarketDataIngestion()
    install_wrapper(live, probe, "preflight" if args.preflight else "run")
    if args.preflight:
        with (Path(live.OFFICIAL) / "simulation.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = probe.daily_store.refresh_for_session(SESSION, as_of=pd.Timestamp.now(tz="UTC"))
            require(pd.to_datetime(result["date"]).max() == PREVIOUS, "Missing final daily context")
            print(result.tail(2).to_string(index=False))
            print("DECEMBER 4 PREFLIGHT: PASSED")
            print("Official blockchain: NOT MODIFIED")
        return
    # The original CLI takes its own exclusive lock and verifies the policy and ledger.
    sys.argv = [sys.argv[0], "--run", "--policy", POLICY]
    live.main()


if __name__ == "__main__":
    main()

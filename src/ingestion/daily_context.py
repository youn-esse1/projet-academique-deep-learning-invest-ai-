
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal


class DailyContextEngine:

    TIMEZONE = "America/New_York"

    FEATURES = [
        "daily_return",
        "daily_momentum_5",
        "daily_momentum_20",
        "daily_volatility_20",
        "daily_rsi_14",
        "daily_ema_gap_50",
        "daily_relative_volume"
    ]

    # 1. Normalize daily historical data

    def normalize_daily(self, daily):

        daily = daily.copy()

        daily.columns = (
            daily.columns.str.lower().str.strip()
        )

        if "date" not in daily.columns:

            daily = daily.reset_index()

            daily = daily.rename(
                columns={"index": "date"}
            )

        dates = pd.to_datetime(
            daily["date"],
            errors="raise"
        )

        if dates.dt.tz is not None:

            dates = (
                dates.dt.tz_convert(self.TIMEZONE)
                .dt.tz_localize(None)
            )

        daily["date"] = dates.dt.normalize()

        required = {
            "open",
            "high",
            "low",
            "close",
            "volume"
        }

        missing = required - set(daily.columns)

        if missing:

            raise ValueError(
                f"Missing daily columns: {missing}"
            )

        for column in required:

            daily[column] = pd.to_numeric(
                daily[column],
                errors="raise"
            )

        numeric = [
            "open",
            "high",
            "low",
            "close",
            "volume"
        ]

        if not np.isfinite(
            daily[numeric].to_numpy(dtype=float)
        ).all():

            raise ValueError("Invalid daily data")

        if (daily[["open", "high", "low", "close"]] <= 0).any().any():

            raise ValueError("Non-positive daily prices")

        if (daily["volume"] < 0).any():

            raise ValueError("Negative daily volume")

        if (
            daily["high"]
            < daily[["open", "close", "low"]].max(axis=1)
        ).any():

            raise ValueError("Invalid daily high")

        if (
            daily["low"]
            > daily[["open", "close", "high"]].min(axis=1)
        ).any():

            raise ValueError("Invalid daily low")

        daily = daily.set_index(
            "date"
        ).sort_index()

        if daily.index.has_duplicates:

            raise ValueError(
                "Duplicate daily sessions"
            )

        return daily

    # 2. Build the exact seven V5 daily features

    def build_daily_features(self, daily):

        daily = self.normalize_daily(daily)

        close = daily["close"]

        volume = daily["volume"]

        features = pd.DataFrame(
            index=daily.index
        )

        # Daily return

        features["daily_return"] = (
            close.pct_change(
                fill_method=None
            )
        )

        # Momentum

        features["daily_momentum_5"] = (
            close.pct_change(
                periods=5,
                fill_method=None
            )
        )

        features["daily_momentum_20"] = (
            close.pct_change(
                periods=20,
                fill_method=None
            )
        )

        # Volatility

        features["daily_volatility_20"] = (
            features["daily_return"]
            .rolling(20)
            .std(ddof=0)
        )

        # RSI

        delta = close.diff()

        gain = delta.clip(lower=0)

        loss = -delta.clip(upper=0)

        avg_gain = gain.rolling(14).mean()

        avg_loss = loss.rolling(14).mean()

        denominator = avg_gain + avg_loss

        rsi = (
            100 * avg_gain / denominator
        )

        features["daily_rsi_14"] = (
            rsi.mask(
                denominator == 0,
                50
            )
        )

        # EMA 50

        ema_50 = close.ewm(
            span=50,
            adjust=False,
            min_periods=50
        ).mean()

        features["daily_ema_gap_50"] = (
            close / ema_50 - 1
        )

        # Relative volume

        volume_mean = (
            volume.shift(1)
            .rolling(20)
            .mean()
        )

        features["daily_relative_volume"] = (
            volume / volume_mean
        )

        return features

    # 3. Attach previous completed daily context
    # to 5-minute candles

    def attach_daily_context(
        self,
        intraday,
        daily
    ):

        intraday = intraday.copy()

        intraday["timestamp"] = pd.to_datetime(
            intraday["timestamp"],
            utc=True
        )

        if intraday["timestamp"].duplicated().any():

            raise ValueError(
                "Duplicate intraday timestamps"
            )

        if not intraday["timestamp"].is_monotonic_increasing:

            raise ValueError(
                "Intraday timestamps must be sorted"
            )

        # Derive New York trading sessions


        # Derive New York trading sessions

        derived_sessions = (
            intraday["timestamp"]
            .dt.tz_convert(self.TIMEZONE)
            .dt.tz_localize(None)
            .dt.normalize()
            .astype("datetime64[ns]")
        )

        if "session" in intraday.columns:

            supplied = (
                pd.to_datetime(intraday["session"])
                .dt.normalize()
                .astype("datetime64[ns]")
            )

            if not supplied.reset_index(drop=True).equals(
                derived_sessions.reset_index(drop=True)
            ):

                raise ValueError(
                    "Session does not match timestamp"
                )

        intraday["session"] = derived_sessions

        # Compute daily features

        daily_features = self.build_daily_features(
            daily
        )

        daily_features = (
            daily_features
            .rename_axis("daily_source_date")
            .reset_index()
        )

        # IMPORTANT:
        # Normalize both merge keys to datetime64[ns]

        intraday["session"] = pd.to_datetime(
            intraday["session"]
        ).astype("datetime64[ns]")

        daily_features["daily_source_date"] = (
            pd.to_datetime(
                daily_features["daily_source_date"]
            ).astype("datetime64[ns]")
        )

        # Verify matching dtypes

        assert (
            intraday["session"].dtype
            == daily_features["daily_source_date"].dtype
        )

        # Causal backward join

        merged = pd.merge_asof(

            intraday.sort_values(
                "session",
                kind="stable"
            ),

            daily_features.sort_values(
                "daily_source_date"
            ),

            left_on="session",

            right_on="daily_source_date",

            direction="backward",

            allow_exact_matches=False
        )

        merged = merged.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        self.verify_context(
            merged,
            daily
        )

        return merged


    # 4. Verify temporal causality and data quality

    def verify_context(self, merged, daily):

        if merged.empty:

            raise ValueError("Empty daily context")

        assert not merged["timestamp"].duplicated().any()

        assert merged["timestamp"].is_monotonic_increasing

        assert merged["daily_source_date"].notna().all()

        # Daily data must always come from an earlier session

        assert (
            merged["daily_source_date"]
            < merged["session"]
        ).all(), "Daily lookahead detected"

        # All seven features must be available

        values = merged[
            self.FEATURES
        ].to_numpy(dtype=float)

        assert np.isfinite(values).all()

        # Daily context must remain constant within a session

        constant = (
            merged.groupby("session")[self.FEATURES]
            .nunique(dropna=False)
            .eq(1)
            .all()
            .all()
        )

        assert constant, "Daily features changed within a session"

        # Verify the actual previous NASDAQ session

        calendar = mcal.get_calendar("NASDAQ")

        start = (
            merged["session"].min()
            - pd.Timedelta(days=30)
        )

        end = merged["session"].max()

        schedule = calendar.schedule(
            start_date=start,
            end_date=end
        )

        sessions = pd.DatetimeIndex(
            schedule.index
        ).normalize()

        previous_sessions = pd.Series(
            sessions,
            index=sessions
        ).shift(1)

        expected_sources = previous_sessions.reindex(
            pd.DatetimeIndex(
                merged["session"]
            )
        )

        actual_sources = pd.DatetimeIndex(
            merged["daily_source_date"]
        )

        expected_sources = pd.DatetimeIndex(
            expected_sources.to_numpy()
        )

        assert actual_sources.equals(
            expected_sources
        ), "Incorrect previous trading session"

        # Verify future daily data cannot affect
        # previously computed daily features

        daily = self.normalize_daily(daily)

        daily_rows = (
            merged.groupby("session")
            .first()
        )

        positions = [
            0,
            len(daily_rows) // 2,
            len(daily_rows) - 1
        ]

        for position in positions:

            row = daily_rows.iloc[position]

            source_date = row["daily_source_date"]

            historical = daily.loc[
                daily.index <= source_date
            ]

            historical_features = (
                self.build_daily_features(
                    historical
                ).iloc[-1]
            )

            np.testing.assert_allclose(

                row[self.FEATURES].to_numpy(
                    dtype=float
                ),

                historical_features.to_numpy(
                    dtype=float
                ),

                rtol=1e-9,

                atol=1e-12
            )

        print("Daily context verification: PASSED")
        print("Temporal causality: PASSED")
        print("Previous session alignment: PASSED")
        print("Daily feature consistency: PASSED")

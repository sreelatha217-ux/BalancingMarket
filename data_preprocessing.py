from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import config


class DataPreprocessor:
    """
    Cleans, validates, indexes, and standardizes multi-source dataframes
    into unified 15-minute intervals.
    """

    def __init__(self):
        self.dk_tz = ZoneInfo(config.TIMEZONE_DK)

    def detect_time_column(self, df: pd.DataFrame) -> str:
        for col in ["TimeUTC", "HourUTC", "TimeDK", "HourDK", "Minutes5UTC", "Minutes5DK", "timestamp_utc"]:
            if col in df.columns:
                return col
        raise ValueError(f"No valid time column found. Available columns: {df.columns.tolist()}")

    def clean_numeric_columns(self, df: pd.DataFrame, columns: list) -> pd.DataFrame:
        df = df.copy()
        for col in columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def remove_duplicates(self, df: pd.DataFrame, time_col: str) -> pd.DataFrame:
        # Keep the latest entry if duplicates exist at the exact same timestamp
        return df.sort_values(time_col).drop_duplicates(subset=[time_col], keep="last")

    def resample_15min(self, df: pd.DataFrame, time_col: str, numeric_cols: list) -> pd.DataFrame:
        """Resamples data up or down to uniform 15-minute frequency steps."""
        if df.empty:
            return pd.DataFrame(columns=["timestamp_utc"] + numeric_cols)

        df = df.copy()
        # Parse into standard UTC datetime format
        if "UTC" in time_col or time_col == "timestamp_utc":
            df["timestamp_utc"] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
        else:
            local_time = pd.to_datetime(df[time_col], errors="coerce")
            df["timestamp_utc"] = (
                local_time
                .dt.tz_localize(self.dk_tz, ambiguous="infer", nonexistent="shift_forward")
                .dt.tz_convert("UTC")
            )

        df = df.dropna(subset=["timestamp_utc"])
        df = self.remove_duplicates(df, "timestamp_utc")

        # Enforce constraints up to current timestamp
        now_utc = pd.Timestamp.now(tz="UTC").floor(config.FREQ)
        df = df[df["timestamp_utc"] <= now_utc]

        if df.empty:
            return pd.DataFrame(columns=["timestamp_utc"] + numeric_cols)

        # Drop non-essential structural columns before grouping/resampling
        keep_cols = ["timestamp_utc"] + [c for c in numeric_cols if c in df.columns]
        df = df[keep_cols].set_index("timestamp_utc")

        # Build 15-minute grid using forward-fill followed by backward-fill
        series = df.resample(config.FREQ).ffill().bfill()
        series = series.replace([np.inf, -np.inf], np.nan).dropna(how="all")

        out = series.reset_index()
        return out

    def prepare_imbalance(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Preprocesses ImbalancePrice dataset."""
        if raw_df.empty:
            return pd.DataFrame()

        targets = [
            config.TARGET_DIRECTION,
            config.TARGET_UP_PRICE,
            config.TARGET_DOWN_PRICE,
            "ImbalancePriceEUR",
            "SatisfiedDemand"
        ]

        time_col = self.detect_time_column(raw_df)
        df = self.clean_numeric_columns(raw_df, [c for c in targets if c != config.TARGET_DIRECTION])

        # Categorical labels like DominatingDirection can remain strings or code mappings
        if config.TARGET_DIRECTION in df.columns:
            df[config.TARGET_DIRECTION] = self._normalize_direction(df[config.TARGET_DIRECTION])

        processed_df = self.resample_15min(df, time_col, targets)
        return processed_df

    def _normalize_direction(self, series: pd.Series) -> pd.Series:
        def clean(v):
            if pd.isna(v):
                return "No direction"
            s = str(v).strip()
            try:
                num = float(s)
                if num > 0:
                    return "Up"
                elif num < 0:
                    return "Down"
                else:
                    return "No direction"
            except ValueError:
                return s  # already text like "Up"/"Down"/"No direction"

        return series.apply(clean)

    def prepare_generation(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Preprocesses GenerationProdTypeExchange dataset."""
        if raw_df.empty:
            return pd.DataFrame()

        time_col = self.detect_time_column(raw_df)

        # Automatically capture numerical production or load values to carry forward
        numeric_cols = [col for col in raw_df.columns if col not in [time_col, "PriceArea"]]
        df = self.clean_numeric_columns(raw_df, numeric_cols)

        processed_df = self.resample_15min(df, time_col, numeric_cols)
        return processed_df
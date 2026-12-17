from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import config


class FeatureEngine:
    """
    Consumes merged market data and transforms it into highly informative
    lagged, rolling, and cyclical time features optimized for XGBoost models.
    """

    def __init__(self):
        self.dk_tz = ZoneInfo(config.TIMEZONE_DK)
        try:
            import holidays
            self.dk_holidays = holidays.Denmark()
        except ImportError:
            print("Warning: 'holidays' package not found. 'is_holiday' will default to 0.")
            self.dk_holidays = None

    def create_derived_aggregates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Combines raw structural production types and cross-border exchange tracks
        into core macro features.
        """
        df = df.copy()

        # 1. Total Wind Generation
        offshore = df.get("OffshoreWindPower", 0)
        onshore = df.get("OnshoreWindPower", 0)
        df["Wind"] = offshore + onshore

        # 2. Total Solar Generation (including self-consumption)
        selfcon = df["SolarPowerSelfCon"].fillna(0) if "SolarPowerSelfCon" in df.columns else 0
        df["Solar"] = df.get("SolarPower", 0) + selfcon

        # 3. Thermal / Centralized Generation
        df["CHP"] = df.get("ProductionLt100MW", 0)
        df["Thermal"] = df.get("ProductionGe100MW", 0)

        # 4. Cross-border Net Transmission Tracks
        exchange_cols = ["ExchangeGermany", "ExchangeNorway", "ExchangeSweden"]
        net_exchange = pd.Series(0, index=df.index)
        for col in exchange_cols:
            if col in df.columns:
                net_exchange += df[col].fillna(0)

        df["Imports"] = net_exchange.apply(lambda x: x if x > 0 else 0)
        df["Exports"] = net_exchange.apply(lambda x: abs(x) if x < 0 else 0)

        return df

    def add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Creates historical lags for core market variables.
        """
        df = df.copy()

        lag_targets = {
            "SpotPrice": "SpotPriceEUR",
            "Demand": "SatisfiedDemand",
            "OffshoreWind": "OffshoreWindPower",
            "OnshoreWind": "OnshoreWindPower",
            "Solar": "Solar",
            "Biomass": "Biomass",
            "ImbalancePrice": "ImbalancePriceEUR",
            "mFRRUp": "mFRRMarginalPriceUpEUR",
            "mFRRDown": "mFRRMarginalPriceDownEUR",
        }

        for col in ["aFRRUp", "aFRRDown"]:
            if col in df.columns:
                lag_targets[col] = col

        for label, col_name in lag_targets.items():
            if col_name in df.columns:
                for lag in config.LAGS:
                    df[f"{label}_lag{lag}"] = df[col_name].shift(lag)

        lag_cols = [c for c in df.columns if any(c.startswith(f"{k}_lag") for k in lag_targets)]
        df[lag_cols] = df[lag_cols].ffill(limit=4)
        return df

    def add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates moving statistics while preventing data leakage via shift(1).
        """
        df = df.copy()

        # 1-Hour Windows (Window = 4 steps of 15 min)
        if "OffshoreWindPower" in df.columns:
            df["OffshoreWind_mean_1h"] = df["OffshoreWindPower"].shift(1).rolling(window=4, min_periods=1).mean()
        if "OnshoreWindPower" in df.columns:
            df["OnshoreWind_mean_1h"] = df["OnshoreWindPower"].shift(1).rolling(window=4, min_periods=1).mean()
        if "SatisfiedDemand" in df.columns:
            df["Demand_mean_1h"] = df["SatisfiedDemand"].shift(1).rolling(window=4, min_periods=1).mean()
        if "SpotPriceEUR" in df.columns:
            df["Spot_std_1h"] = df["SpotPriceEUR"].shift(1).rolling(window=4, min_periods=1).std().fillna(0)

        # Multi-Step Rolling Means
        for window in config.ROLLING_WINDOWS:
            if window != 4:
                if "SpotPriceEUR" in df.columns:
                    df[f"Spot_mean_{window}steps"] = df["SpotPriceEUR"].shift(1).rolling(window=window, min_periods=1).mean()
                if "OffshoreWindPower" in df.columns:
                    df[f"OffshoreWind_mean_{window}steps"] = df["OffshoreWindPower"].shift(1).rolling(window=window, min_periods=1).mean()
                if "OnshoreWindPower" in df.columns:
                    df[f"OnshoreWind_mean_{window}steps"] = df["OnshoreWindPower"].shift(1).rolling(window=window, min_periods=1).mean()

        # Forecast-Error Rolling Means
        for err_col in ["Offshore_Wind_Forecast_Error", "Onshore_Wind_Forecast_Error", "Solar_Forecast_Error"]:
            if err_col in df.columns:
                df[f"{err_col}_mean_1h"] = df[err_col].shift(1).rolling(window=4, min_periods=1).mean()

        return df

    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encodes calendar indicators and continuous sine/cosine cyclical time features.
        """
        df = df.copy()

        if "timestamp_utc" in df.columns:
            local_times = pd.to_datetime(df["timestamp_utc"], utc=True).dt.tz_convert(self.dk_tz)
        else:
            raise KeyError("Primary 'timestamp_utc' column missing from training matrix.")

        df["hour"] = local_times.dt.hour
        df["minute"] = local_times.dt.minute
        df["dayofweek"] = local_times.dt.dayofweek
        df["month"] = local_times.dt.month
        df["quarter"] = local_times.dt.quarter

        df["is_weekend"] = local_times.dt.dayofweek.isin([5, 6]).astype(int)

        if self.dk_holidays is not None:
            df["is_holiday"] = local_times.apply(lambda x: x.date() in self.dk_holidays).astype(int)
        else:
            df["is_holiday"] = 0

        # Cyclical Hour Encodings
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)

        return df

    def build_features(self, input_csv_path: Path = config.MERGED_DATASET_CSV) -> pd.DataFrame:
        if not input_csv_path.exists():
            raise FileNotFoundError(f"Source file not detected at: {input_csv_path}.")

        print(f"Loading merged dataset context from: {input_csv_path}")
        df = pd.read_csv(input_csv_path)

        if "timestamp_utc" in df.columns:
            df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"])
            df = df.sort_values("timestamp_utc").reset_index(drop=True)

        print("Transforming features...")
        df = self.create_derived_aggregates(df)
        df = self.add_lag_features(df)
        df = self.add_rolling_features(df)
        df = self.add_time_features(df)

        # Drop initial warmup rows containing NaN values from shifts
        max_lookback = max(config.LAGS)
        df = df.iloc[max_lookback:].reset_index(drop=True)

        config.FEATURE_DATASET_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(config.FEATURE_DATASET_CSV, index=False)
        print(f"Successfully updated feature dataset at: {config.FEATURE_DATASET_CSV} ({len(df)} rows, {len(df.columns)} features)")

        return df


if __name__ == "__main__":
    engine = FeatureEngine()
    try:
        engine.build_features()
    except Exception as e:
        print(f"Pipeline execution completed with note: {e}")
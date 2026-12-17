""""
FlexTrader Flexibility forecast
Author: Sreelatha Aihloor Subramanyam
Project: FlexTrader

forecast_engine.py

Fetches Energinet's published wind/solar generation FORECASTS (Forecasts_5Min),
aligns them to the same 15-min UTC grid as the rest of the pipeline, and computes
forecast-error features (forecast vs. actual) that are the key physical driver
behind up/down regulation events.

NOTE ON SCHEMA:
Confirmed live: ['Minutes5UTC', 'Minutes5DK', 'PriceArea', 'ForecastType',
'ForecastDayAhead', 'Forecast5Hour', 'Forecast1Hour', 'ForecastCurrent',
'TimestampUTC', 'TimestampDK'] — "long" format with one row per
(time, ForecastType). Confirmed categories: 'Offshore Wind', 'Onshore Wind',
'Solar'. These are kept SEPARATE all the way through (not summed into a
single "Wind" total), because the actual generation side (GenerationProdTypeExchange)
also reports OffshoreWindPower and OnshoreWindPower as separate columns, and we
want an apples-to-apples forecast-error signal per category.
"""

from typing import Optional
import pandas as pd
import config
from energidata_client import EnergiDataServiceClient
from data_preprocessing import DataPreprocessor


# ---------------------------------------------------------------------------
# Confirmed schema (from live API response):
# ['Minutes5UTC', 'Minutes5DK', 'PriceArea', 'ForecastType',
#  'ForecastDayAhead', 'Forecast5Hour', 'Forecast1Hour', 'ForecastCurrent',
#  'TimestampUTC', 'TimestampDK']
#
# It's "long" format: one row per (time, ForecastType), with several horizon
# columns showing what the forecast looked like at different lead times.
#
# We use ForecastCurrent instead of Forecast1Hour/Forecast5Hour because those
# two are only populated once the target timestamp falls within that horizon
# window of "now" — for targets further out (confirmed empirically: >5h out,
# Forecast5Hour is NaN; >1h out, Forecast1Hour is NaN) they're blank.
# ForecastCurrent and ForecastDayAhead were both confirmed 0% null across a
# full 24h day-ahead window; ForecastCurrent is used since it's the more
# up-to-date estimate of the two.
# ---------------------------------------------------------------------------
LONG_FORECAST_TYPE_COL = "ForecastType"
LONG_VALUE_COL = "ForecastCurrent"

# Canonical output column names — kept separate per category throughout.
OFFSHORE_WIND_FORECAST_COL = "Offshore_Wind_Forecast"
ONSHORE_WIND_FORECAST_COL = "Onshore_Wind_Forecast"
SOLAR_FORECAST_COL = "Solar_Forecast"
FORECAST_VALUE_COLS = [OFFSHORE_WIND_FORECAST_COL, ONSHORE_WIND_FORECAST_COL, SOLAR_FORECAST_COL]

# Actual generation columns, as they come straight from GenerationProdTypeExchange
# (raw API names — data_preprocessing.prepare_generation() passes them through
# unchanged, it does NOT rename them to "Wind"/"Solar" anywhere).
ACTUAL_OFFSHORE_WIND_COL = "OffshoreWindPower"
ACTUAL_ONSHORE_WIND_COL = "OnshoreWindPower"
ACTUAL_SOLAR_COL = "SolarPower"
ACTUAL_SOLAR_SELFCON_COL = "SolarPowerSelfCon"  # behind-the-meter solar, added on top of SolarPower


class ForecastEngine:
    """
    Fetches Energinet's forward-looking wind/solar production forecasts and
    merges them against the actual generation data already in the pipeline,
    producing forecast-error features for training and forecast-only features
    for genuine future-horizon inference. Offshore Wind, Onshore Wind, and
    Solar are kept as separate signals throughout — never summed into one
    combined "Wind" total.
    """

    def __init__(self):
        self.client = EnergiDataServiceClient()
        self.preprocessor = DataPreprocessor()

    def fetch_raw_forecast(self, start: str, end: str) -> pd.DataFrame:
        print(f"Fetching forecast data from: {config.FORECAST_URL}")
        raw = self.client.fetch_dataset(config.FORECAST_URL, start, end)
        if raw.empty:
            print("Warning: no forecast records returned for this window.")
            return raw

        print("Raw forecast columns received from API:")
        print(list(raw.columns))
        if LONG_FORECAST_TYPE_COL in raw.columns:
            print(f"Unique {LONG_FORECAST_TYPE_COL} values:")
            print(raw[LONG_FORECAST_TYPE_COL].unique().tolist())
        return raw

    def _reshape_long(self, raw: pd.DataFrame) -> pd.DataFrame:
        """
        Pivots the long-format API response into wide form, keeping each
        ForecastType category (Offshore Wind, Onshore Wind, Solar) as its
        own separate column — no summing across categories.
        """
        time_col = self.preprocessor.detect_time_column(raw)
        pivot = raw.pivot_table(
            index=time_col,
            columns=LONG_FORECAST_TYPE_COL,
            values=LONG_VALUE_COL,
            aggfunc="mean",
        ).reset_index()

        available_categories = [c for c in pivot.columns if c != time_col]

        offshore_cols = [c for c in pivot.columns if "offshore" in str(c).lower() and "wind" in str(c).lower()]
        onshore_cols = [c for c in pivot.columns if "onshore" in str(c).lower() and "wind" in str(c).lower()]
        solar_cols = [c for c in pivot.columns if "solar" in str(c).lower()]

        if not offshore_cols:
            print(f"Warning: no ForecastType category containing 'offshore wind' found. "
                  f"Available categories: {available_categories}")
        if not onshore_cols:
            print(f"Warning: no ForecastType category containing 'onshore wind' found. "
                  f"Available categories: {available_categories}")
        if not solar_cols:
            print(f"Warning: no ForecastType category containing 'solar' found. "
                  f"Available categories: {available_categories}")

        # .sum(axis=1) here only guards against accidental duplicate category
        # labels for the SAME physical category (e.g. price-area variants) —
        # it is NOT combining Offshore with Onshore; each stays in its own column.
        pivot[OFFSHORE_WIND_FORECAST_COL] = pivot[offshore_cols].sum(axis=1) if offshore_cols else 0.0
        pivot[ONSHORE_WIND_FORECAST_COL] = pivot[onshore_cols].sum(axis=1) if onshore_cols else 0.0
        pivot[SOLAR_FORECAST_COL] = pivot[solar_cols].sum(axis=1) if solar_cols else 0.0

        return pivot[[time_col] + FORECAST_VALUE_COLS]

    def prepare_forecast(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Reshapes raw API output into canonical forecast columns on the 15-min UTC grid."""
        if raw.empty:
            return pd.DataFrame()

        reshaped = self._reshape_long(raw)
        time_col = self.preprocessor.detect_time_column(reshaped)
        processed = self.preprocessor.resample_15min(reshaped, time_col, FORECAST_VALUE_COLS)
        return processed[["timestamp_utc"] + FORECAST_VALUE_COLS]

    def add_forecast_error_features(self, merged_df: pd.DataFrame, forecast_df: pd.DataFrame) -> pd.DataFrame:
        """
        Joins forecast values onto the main merged dataset and computes the
        forecast-error signal (actual - forecast), SEPARATELY per category:
        Offshore Wind, Onshore Wind, Solar. A large positive error means that
        category overperformed its forecast -> system tends long -> pushes
        toward DOWN-regulation. A large negative error -> system tends short ->
        pushes toward UP-regulation.

        IMPORTANT: the actual generation columns are the raw
        GenerationProdTypeExchange names (OffshoreWindPower, OnshoreWindPower,
        SolarPower, SolarPowerSelfCon) — data_preprocessing.prepare_generation()
        does not rename these to "Wind"/"Solar", so we must reference the real
        column names directly rather than assuming a combined "Wind"/"Solar"
        column exists on merged_df.
        """
        error_cols = [
            "Offshore_Wind_Forecast_Error",
            "Onshore_Wind_Forecast_Error",
            "Solar_Forecast_Error",
        ]

        if forecast_df.empty:
            print("No forecast data available to merge; skipping forecast-error features.")
            for col in FORECAST_VALUE_COLS + error_cols:
                merged_df[col] = pd.NA
            return merged_df

        out = pd.merge(merged_df, forecast_df, on="timestamp_utc", how="left")

        if ACTUAL_OFFSHORE_WIND_COL in out.columns:
            out["Offshore_Wind_Forecast_Error"] = out[ACTUAL_OFFSHORE_WIND_COL] - out[OFFSHORE_WIND_FORECAST_COL]
        else:
            print(f"Warning: '{ACTUAL_OFFSHORE_WIND_COL}' not found in merged data; "
                  f"Offshore_Wind_Forecast_Error will not be computed.")

        if ACTUAL_ONSHORE_WIND_COL in out.columns:
            out["Onshore_Wind_Forecast_Error"] = out[ACTUAL_ONSHORE_WIND_COL] - out[ONSHORE_WIND_FORECAST_COL]
        else:
            print(f"Warning: '{ACTUAL_ONSHORE_WIND_COL}' not found in merged data; "
                  f"Onshore_Wind_Forecast_Error will not be computed.")

        if ACTUAL_SOLAR_COL in out.columns:
            actual_solar = out[ACTUAL_SOLAR_COL]
            if ACTUAL_SOLAR_SELFCON_COL in out.columns:
                actual_solar = actual_solar + out[ACTUAL_SOLAR_SELFCON_COL].fillna(0.0)
            out["Solar_Forecast_Error"] = actual_solar - out[SOLAR_FORECAST_COL]
        else:
            print(f"Warning: '{ACTUAL_SOLAR_COL}' not found in merged data; "
                  f"Solar_Forecast_Error will not be computed.")

        # Forward-fill short publication gaps only, same convention as lag features
        for col in FORECAST_VALUE_COLS + error_cols:
            if col in out.columns:
                out[col] = out[col].ffill(limit=4)

        return out

    # -----------------------------------------------------------------
    # Day-ahead spot price: unlike Wind/Solar, this is published a full
    # day in advance for every hour of the next day. That means the price
    # for your *target* delivery timestamp is already known right now —
    # not just its historical lags. We fetch it the same way as the
    # existing IMBALANCE_URL/GENERATION_URL calls in data_engine.py.
    # DayAheadPrices is hourly; we resample to the 15-min grid like everything else.
    # -----------------------------------------------------------------
    def fetch_raw_dayahead(self, start: str, end: str) -> pd.DataFrame:
        print(f"Fetching day-ahead price data from: {config.DAYAHEAD_URL}")
        raw = self.client.fetch_dataset(config.DAYAHEAD_URL, start, end)
        if raw.empty:
            print("Warning: no day-ahead price records returned for this window.")
            return raw
        print("Raw day-ahead price columns received from API:")
        print(list(raw.columns))
        return raw

    def prepare_dayahead(self, raw: pd.DataFrame) -> pd.DataFrame:
        if raw.empty:
            return pd.DataFrame()

        time_col = self.preprocessor.detect_time_column(raw)
        price_col = "DayAheadPriceEUR" if "DayAheadPriceEUR" in raw.columns else None  # FIXED name
        if price_col is None:
            print(f"Warning: 'DayAheadPriceEUR' not found in day-ahead response. "
                  f"Available columns: {raw.columns.tolist()}")
            return pd.DataFrame()

        clean = self.preprocessor.clean_numeric_columns(raw, [price_col])
        processed = self.preprocessor.resample_15min(clean, time_col, [price_col])
        return processed.rename(columns={price_col: "SpotPriceEUR_Known"})

    def add_known_future_price(self, merged_df: pd.DataFrame, dayahead_df: pd.DataFrame) -> pd.DataFrame:
        """Merges the day-ahead-known spot price onto the main dataset by timestamp."""
        if dayahead_df.empty:
            merged_df["SpotPriceEUR_Known"] = pd.NA
            return merged_df
        out = pd.merge(merged_df, dayahead_df, on="timestamp_utc", how="left")
        out["SpotPriceEUR_Known"] = out["SpotPriceEUR_Known"].ffill(limit=4)
        return out


if __name__ == "__main__":
    # Quick standalone check: fetch the last few days and print what comes back,
    # so you can confirm the schema before wiring this into the main pipeline.
    engine = ForecastEngine()
    now = pd.Timestamp.now(tz="UTC")
    start = (now - pd.Timedelta(days=3)).strftime("%Y-%m-%dT%H:%M")
    end = now.strftime("%Y-%m-%dT%H:%M")

    raw = engine.fetch_raw_forecast(start, end)
    if not raw.empty:
        print("\n========== RAW DATA SUMMARY ==========")

        print("\nColumns:")
        print(raw.columns.tolist())

        print("\nEarliest Minutes5UTC:")
        print(raw["Minutes5UTC"].min())

        print("\nLatest Minutes5UTC:")
        print(raw["Minutes5UTC"].max())

        print("\nForecastCurrent missing values:")
        print(raw["ForecastCurrent"].isna().sum())

        print("\nLast 10 raw rows:")
        print(
            raw[
                [
                    "Minutes5UTC",
                    "ForecastType",
                    "Forecast1Hour",
                    "ForecastCurrent",
                    "TimestampUTC",
                ]
            ].tail(10).to_string(index=False)
        )

        prepared = engine.prepare_forecast(raw)

        print("\n========== PREPARED DATA (separate categories) ==========")
        print(prepared.tail(10).to_string(index=False))

        print("\nLatest prepared timestamp:")
        print(prepared["timestamp_utc"].max())
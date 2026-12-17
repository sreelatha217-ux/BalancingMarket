from typing import Tuple, Dict, Any
from zoneinfo import ZoneInfo
import pandas as pd
import config

from energidata_client import EnergiDataServiceClient, FetchInfo
from data_preprocessing import DataPreprocessor
from data_merger import DatasetMerger
from forecast_engine import ForecastEngine
from utils import save_json


class PriceDataEngine:
    """
    Facade orchestrator managing sequential extraction, transformation,
    merging, and compilation of analytical metadata records.
    """

    def __init__(self):
        self.client = EnergiDataServiceClient()
        self.preprocessor = DataPreprocessor()
        self.merger = DatasetMerger()
        self.forecast_engine = ForecastEngine()
        self.dk_tz = ZoneInfo(config.TIMEZONE_DK)

    def _determine_fetch_windows(self) -> Tuple[str, str]:
        """Calculates download range bounds using config parameters."""
        now_dk = pd.Timestamp.now(tz=self.dk_tz).floor(config.FREQ)

        if config.MERGED_DATASET_CSV.exists():
            try:
                existing_df = pd.read_csv(config.MERGED_DATASET_CSV)
                if "timestamp_utc" in existing_df.columns and not existing_df.empty:
                    last_utc = pd.to_datetime(existing_df["timestamp_utc"], utc=True).max()
                    # Backtrack 1 day to handle downstream corrections
                    start_dk = (last_utc.tz_convert(self.dk_tz) - pd.Timedelta(days=1)).floor(config.FREQ)
                    return start_dk.strftime("%Y-%m-%dT%H:%M"), now_dk.strftime("%Y-%m-%dT%H:%M")
            except Exception as e:
                print(f"Cache file corrupted or unreadable ({e}). Rebuilding entire timeline context.")

        start_dk = now_dk - pd.DateOffset(years=config.YEARS_BACK)
        return start_dk.strftime("%Y-%m-%dT%H:%M"), now_dk.strftime("%Y-%m-%dT%H:%M")

    def _load_historical_cache(self) -> pd.DataFrame:
        if not config.MERGED_DATASET_CSV.exists():
            return pd.DataFrame()
        df = pd.read_csv(config.MERGED_DATASET_CSV)
        if "timestamp_utc" in df.columns:
            df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
        return df

    def create_metadata(self, combined_df: pd.DataFrame, start_str: str, end_str: str, raw_count: int) -> Dict[
        str, Any]:
        return {
            "run_time_DK": pd.Timestamp.now(tz=self.dk_tz).strftime("%Y-%m-%d %H:%M:%S%z"),
            "price_area": config.PRICE_AREA,
            "frequency": config.FREQ,
            "prediction_length": str(config.PREDICTION_LENGTH),
            "requested_start": start_str,
            "requested_end": end_str,
            "estimated_new_raw_records": str(raw_count),
            "total_records_in_cache": str(len(combined_df)),
            "available_history_start_utc": str(combined_df["timestamp_utc"].iloc[0]) if not combined_df.empty else "",
            "available_history_end_utc": str(combined_df["timestamp_utc"].iloc[-1]) if not combined_df.empty else "",
        }

    def update_cache(self) -> Tuple[pd.DataFrame, FetchInfo]:
        """
        Runs the daily or real-time pipeline workflow:
        Download -> Prepare separately -> Merge -> Validate -> Cache Save
        """
        start_str, end_str = self._determine_fetch_windows()
        cache_df = self._load_historical_cache()

        # Step 1: Download
        raw_imbalance = self.client.fetch_dataset(config.IMBALANCE_URL, start_str, end_str)
        raw_generation = self.client. fetch_dataset(config.GENERATION_URL, start_str, end_str)
        raw_forecast = self.forecast_engine.fetch_raw_forecast(start_str, end_str)  #
        raw_dayahead = self.forecast_engine.fetch_raw_dayahead(start_str, end_str)

        # Step 2: Clean and Preprocess separately
        prep_imbalance = self.preprocessor.prepare_imbalance(raw_imbalance)
        prep_generation = self.preprocessor.prepare_generation(raw_generation)
        prep_forecast = self.forecast_engine.prepare_forecast(raw_forecast)  #
        prep_dayahead = self.forecast_engine.prepare_dayahead(raw_dayahead)

        # Step 3: Merge incoming update batch
        new_merged = self.merger.merge(prep_imbalance, prep_generation)
        new_merged = self.forecast_engine.add_forecast_error_features(new_merged, prep_forecast)  # NEW
        new_merged = self.forecast_engine.add_known_future_price(new_merged, prep_dayahead)

        # Combine the new batch with historical data if a cache exists
        if cache_df.empty:
            combined = new_merged
        else:
            if not new_merged.empty:
                combined = pd.concat([cache_df, new_merged], ignore_index=True)
                # Parse date structures again to ensure consistency
                combined["timestamp_utc"] = pd.to_datetime(combined["timestamp_utc"], utc=True, errors="coerce")
                # Drop overlapping intervals, keeping the newest API records
                combined = combined.sort_values("timestamp_utc").drop_duplicates(subset=["timestamp_utc"], keep="last")
            else:
                combined = cache_df

        if combined.empty:
            raise ValueError("Data pipeline execution halted: Resulting data array is empty.")

        # Enforce local data length constraints (e.g., keeping historical data up to 1 year back)
        cutoff = pd.Timestamp.now(tz="UTC").floor(config.FREQ) - pd.DateOffset(years=config.YEARS_BACK)
        combined = combined[combined["timestamp_utc"] >= cutoff].sort_values("timestamp_utc").reset_index(drop=True)

        # Step 4: Validate and Save
        self.merger.validate(combined)

        total_raw = len(raw_imbalance) + len(raw_generation)
        metadata = self.create_metadata(combined, start_str, end_str, total_raw)

        save_json(config.LATEST_METADATA_JSON, metadata)
        self.merger.save_outputs(combined, new_merged, metadata)

        info = FetchInfo(
            requested_start=start_str,
            requested_end=end_str,
            raw_records=total_raw,
            prepared_records=len(combined),
            available_start_utc=metadata["available_history_start_utc"],
            available_end_utc=metadata["available_history_end_utc"]
        )

        return combined, info
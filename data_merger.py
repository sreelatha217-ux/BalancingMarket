from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import config
from utils import make_excel_safe


class DatasetMerger:
    """
    Joins multiple distinct preprocessed DataFrames on an exact timestamp axis
    and writes standardized variations of datasets to persistent file storage.
    """

    def __init__(self):
        self.dk_tz = ZoneInfo(config.TIMEZONE_DK)

    def merge(self, imbalance_df: pd.DataFrame, generation_df: pd.DataFrame) -> pd.DataFrame:
        """Outer joins datasets based on their UTC timestamps."""
        if imbalance_df.empty and generation_df.empty:
            return pd.DataFrame()
        elif imbalance_df.empty:
            merged = generation_df.copy()
        elif generation_df.empty:
            merged = imbalance_df.copy()
        else:
            # Synchronize timeseries using an outer join
            merged = pd.merge(imbalance_df, generation_df, on="timestamp_utc", how="outer")

        merged = merged.sort_values("timestamp_utc").reset_index(drop=True)

        # Inject readable local Danish timestamps matching the UTC timeline
        if "timestamp_utc" in merged.columns and not merged.empty:
            merged["timestamp_DK"] = (
                merged["timestamp_utc"]
                .dt.tz_convert(self.dk_tz)
                .dt.strftime("%Y-%m-%d %H:%M:%S%z")
            )

        # Reorder to keep time tracks upfront
        cols = ["timestamp_utc", "timestamp_DK"]
        other_cols = [c for c in merged.columns if c not in cols]
        return merged[cols + other_cols]

    def validate(self, df: pd.DataFrame) -> bool:
        """Asserts foundational health checks on the finalized training set."""
        if df.empty:
            print("Validation Failed: Empty dataset pipeline generated.")
            return False
        if "timestamp_utc" not in df.columns:
            print("Validation Failed: Missing primary 'timestamp_utc' index tracking column.")
            return False

        null_counts = df.isnull().sum()
        print("\n--- Pipeline Validation Metrics ---")
        print(f"Total Rows: {len(df)}")
        print("Missing fields across features:")
        print(null_counts[null_counts > 0] if any(null_counts > 0) else "None")
        return True

    def save_outputs(self, df: pd.DataFrame, history_df: pd.DataFrame, metadata: dict) -> None:
        """Saves clean data files to disk for modeling tools."""
        config.MERGED_DATASET_CSV.parent.mkdir(parents=True, exist_ok=True)

        # Write flat training sets
        df.to_csv(config.MERGED_DATASET_CSV, index=False)

        # Export comprehensive multi-sheet Excel reports
        metadata_df = pd.DataFrame({"Item": list(metadata.keys()), "Value": list(metadata.values())})

        with pd.ExcelWriter(config.LATEST_REPORT_XLSX, engine="openpyxl") as writer:
            make_excel_safe(metadata_df).to_excel(writer, sheet_name="Metadata", index=False)
            make_excel_safe(df).to_excel(writer, sheet_name="Merged_Training_Set", index=False)
            if not history_df.empty:
                make_excel_safe(history_df).to_excel(writer, sheet_name="Recent_History", index=False)

        print(f"Successfully updated production csv training source: {config.MERGED_DATASET_CSV}")
        print(f"Successfully generated structured operator report: {config.LATEST_REPORT_XLSX}")
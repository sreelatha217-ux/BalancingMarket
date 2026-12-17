"""
FlexTrader — Main Pipeline Orchestrator
Author: Sreelatha Aihloor Subramanyam

Runs the full forecasting pipeline end-to-end, in the correct order:
  1. DataEngine       -> fetches latest imbalance/generation/forecast/day-ahead
                         data from Energinet, updates merged_training_dataset.csv
  2. FeatureEngine    -> rebuilds feature_dataset.csv (lags, rolling, calendar,
                         forecast-error features) from the merged dataset
  3. DirectionEngine  -> predicts Up/Down/No-direction for the next hour
                         (auto-retrains if the feature schema changed)
  4. PriceEngine      -> predicts Up-Regulation and Down-Regulation prices
                         for the next hour (auto-retrains if schema changed)
  5. DecisionEngine   -> merges direction + price forecasts, applies battery
                         constraints, writes the final bid plan + dashboard

Run this single file instead of calling each script :
    python main.py
"""

import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import config
from utils import save_json
from data_engine import PriceDataEngine
from feature_engine import FeatureEngine
from direction_engine import DirectionEngine
from price_engine import UpPriceEngine, DownPriceEngine
from decision_engine import DecisionEngine


def run_pipeline():
    run_started_at = datetime.now(timezone.utc)
    print("=" * 75)
    print(f"FLEXTRADER PIPELINE RUN STARTED — {run_started_at.strftime('%Y-%m-%d %H:%M:%S')} UTC")
    print("=" * 75)

    try:
        # ---------------------------------------------------------------
        # Step 1: Refresh raw market data from Energinet (imbalance,
        # generation, wind/solar forecast, day-ahead spot price)
        # ---------------------------------------------------------------
        print("\n[1/5] Updating market data cache...")
        data_engine = PriceDataEngine()
        data_engine.update_cache()

        # ---------------------------------------------------------------
        # Step 2: Rebuild engineered features from the refreshed merged data
        # ---------------------------------------------------------------
        print("\n[2/5] Rebuilding feature dataset...")
        feature_engine = FeatureEngine()
        feature_df = feature_engine.build_features()

        if feature_df.empty:
            raise RuntimeError("Feature dataset is empty after build_features(). Aborting pipeline.")

        latest_feature_ts = feature_df["timestamp_utc"].max()
        print(f"    Feature dataset 'as of' timestamp: {latest_feature_ts}")

        # ---------------------------------------------------------------
        # Step 3: Direction prediction (Up / Down / No direction)
        # ---------------------------------------------------------------
        print("\n[3/5] Running direction forecast...")
        direction_engine = DirectionEngine()
        direction_forecast = direction_engine.predict_next_hour()
        direction_engine.print_operator_view(direction_forecast)

        # ---------------------------------------------------------------
        # Step 4: Price predictions (Up-Regulation and Down-Regulation)
        # ---------------------------------------------------------------
        print("\n[4/5] Running price forecasts...")
        up_engine = UpPriceEngine()
        down_engine = DownPriceEngine()

        print("\n  -- Up-Regulation Price (backtest-style) --")
        up_forecast = up_engine.predict_next_hour()
        print(up_forecast.to_string(index=False))

        print("\n  -- Down-Regulation Price (backtest-style) --")
        down_forecast = down_engine.predict_next_hour()
        print(down_forecast.to_string(index=False))

        print("\n  -- Up-Regulation Price (LIVE future) --")
        up_live = up_engine.predict_next_hour_live()
        print(up_live.to_string(index=False))

        print("\n  -- Down-Regulation Price (LIVE future) --")
        down_live = down_engine.predict_next_hour_live()
        print(down_live.to_string(index=False))

        # ---------------------------------------------------------------
        # Step 5: Combine everything into the final operator dashboard
        # ---------------------------------------------------------------
        print("\n[5/5] Compiling final decision dashboard...")
        decision_engine = DecisionEngine()
        decision_engine.run_engine()

        run_finished_at = datetime.now(timezone.utc)
        duration = (run_finished_at - run_started_at).total_seconds()
        print("\n" + "=" * 75)
        print(f"PIPELINE RUN COMPLETE — data as of {latest_feature_ts} "
              f"(run took {duration:.1f}s, finished {run_finished_at.strftime('%Y-%m-%d %H:%M:%S')} UTC)")
        print("=" * 75)

        # NEW: write a small metadata file so the web app / dashboard can show
        # "Last updated: ..." instead of leaving the reader to guess why the
        # prediction dates keep moving forward each time the pipeline runs.
        metadata = {
            "run_started_utc": run_started_at.isoformat(),
            "run_finished_utc": run_finished_at.isoformat(),
            "run_duration_seconds": round(duration, 1),
            "feature_dataset_as_of": str(latest_feature_ts),
            "feature_dataset_rows": len(feature_df),
            "feature_dataset_columns": len(feature_df.columns),
        }
        metadata_path = Path(getattr(config, "REPORT_DIR", "reports")) / "pipeline_run_metadata.json"
        save_json(metadata_path, metadata)
        print(f"Pipeline run metadata written to: {metadata_path}")

    except Exception as e:
        print("\n" + "!" * 75)
        print(f"PIPELINE RUN FAILED: {e}")
        traceback.print_exc()
        print("!" * 75)
        sys.exit(1)


if __name__ == "__main__":
    run_pipeline()
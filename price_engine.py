import os
from pathlib import Path
from typing import Tuple, Dict, Any, Optional
from zoneinfo import ZoneInfo
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
import joblib
import config
from forecast_engine import ForecastEngine


class _BasePriceEngine:
    """
    Internal foundation class implementing core data preparation, training loops,
    sequential verification splits, and file exports for XGBoost Regressors.
    """

    def __init__(self, model_path: Path, output_csv_path: Path, label: str):
        self.target_col = "ImbalancePriceEUR"
        self.model_path = model_path
        self.output_csv_path = output_csv_path
        self.label = label
        self.random_state = config.RANDOM_STATE
        self.dk_tz = ZoneInfo(config.TIMEZONE_DK)
        self.metrics_path = config.REPORT_DIR / f"model_metrics_{self.label.lower()}.json"

    def _extract_custom_target(self, df: pd.DataFrame) -> pd.Series:
        """
        Overridden by child classes to implement directional pricing logic
        from the signed ImbalancePriceEUR column.
        """
        raise NotImplementedError

    def _prepare_xy(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        df = df.copy()

        if self.target_col not in df.columns:
            raise KeyError(
                f"Target metric column '{self.target_col}' missing from feature dataset matrix."
            )

        df[self.target_col] = pd.to_numeric(df[self.target_col], errors="coerce")
        y_raw = self._extract_custom_target(df)

        valid_idx = y_raw.dropna().index
        df = df.loc[valid_idx]
        y_raw = y_raw.loc[valid_idx]

        y = np.log1p(y_raw)

        # Clean feature selection: Drop everything specified in central config
        features = [
            col for col in df.columns if col not in config.SYSTEM_EXCLUDED_COLS
        ]

        return df[features], y

    def _save_metrics(self, mae: float, rmse: float, r2: float, n_test_rows: int) -> None:
        """Persist accuracy metrics from the most recent training run to disk."""
        metrics = {
            "label": self.label,
            "mae_eur_per_mwh": round(float(mae), 2),
            "rmse_eur_per_mwh": round(float(rmse), 2),
            "r2": round(float(r2), 4),
            "n_test_rows": int(n_test_rows),
            "trained_at_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M:%S UTC"),
        }
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

    def _load_metrics(self) -> Optional[dict]:
        """Load the last-saved accuracy metrics for this model, if any exist yet."""
        if not self.metrics_path.exists():
            return None
        try:
            with open(self.metrics_path, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None

    def _print_accuracy_banner(self) -> None:
        """Print last-known accuracy metrics along with forecasts for contextual validation."""
        metrics = self._load_metrics()
        if metrics is None:
            print(f"[{self.label}] No saved accuracy metrics yet (model hasn't been trained "
                  f"and evaluated in this environment). Run train_and_evaluate() at least once.")
            return
        print(f"[{self.label}] Model accuracy (from training on {metrics['trained_at_utc']}, "
              f"n={metrics['n_test_rows']} test rows): "
              f"MAE={metrics['mae_eur_per_mwh']} EUR/MWh, "
              f"RMSE={metrics['rmse_eur_per_mwh']} EUR/MWh, "
              f"R²={metrics['r2']}")

    def train_and_evaluate(self, data_path: Path = config.FEATURE_DATASET_CSV) -> XGBRegressor:
        """
        Executes a historical chronological train/test split, trains an XGBRegressor
        with tuned hyperparameters from config.py, and prints evaluation metrics.
        """
        if not data_path.exists():
            raise FileNotFoundError(f"Feature matrix not found at {data_path}. Run FeatureEngine first.")

        print(f"[{self.label}] Loading feature dataset for regression training...")
        df = pd.read_csv(data_path)

        X, y = self._prepare_xy(df)

        # Chronological sequential cut to preserve temporal structure
        total_rows = len(df)
        test_split_idx = int(total_rows * (1 - config.TEST_SIZE))

        X_train, X_test = X.iloc[:test_split_idx], X.iloc[test_split_idx:]
        y_train, y_test = y.iloc[:test_split_idx], y.iloc[test_split_idx:]

        print(f"[{self.label}] Train Shape: {X_train.shape}, Test Shape: {X_test.shape}")

        model = XGBRegressor(
            objective=config.OBJECTIVE_REGRESSION,
            max_depth=config.MAX_DEPTH,
            learning_rate=config.LEARNING_RATE,
            n_estimators=config.N_ESTIMATORS,
            subsample=config.SUBSAMPLE,
            colsample_bytree=config.COLSAMPLE_BYTREE,
            min_child_weight=config.MIN_CHILD_WEIGHT,
            gamma=config.GAMMA,
            random_state=self.random_state,
            eval_metric="rmse"
        )

        print(f"[{self.label}] Fitting XGBoost Regressor...")
        model.fit(X_train, y_train)

        # Evaluate performance markers
        y_pred_log = model.predict(X_test)
        y_test_real = np.expm1(y_test)
        y_pred_real = np.expm1(y_pred_log)

        mae = mean_absolute_error(y_test_real, y_pred_real)
        rmse = np.sqrt(mean_squared_error(y_test_real, y_pred_real))
        r2 = r2_score(y_test_real, y_pred_real)

        print(f"\n================ [{self.label}] METRICS ================")
        print(f"Mean Absolute Error (MAE): {mae:.2f} EUR/MWh")
        print(f"Root Mean Squared Error (RMSE): {rmse:.2f} EUR/MWh")
        print(f"R-squared Score (R²): {r2:.4f}")
        print("========================================================\n")

        self._save_metrics(mae, rmse, r2, n_test_rows=len(X_test))

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, self.model_path)
        print(f"[{self.label}] Saved optimized regressor binary directly to: {self.model_path}")

        # Save feature importances
        importances = pd.Series(model.feature_importances_, index=X_train.columns)
        importances = importances.sort_values(ascending=False)
        importance_path = config.REPORT_DIR / f"feature_importance_{self.label.lower()}.csv"
        importances.to_csv(importance_path, header=["importance"])
        print(f"[{self.label}] Feature importances saved to: {importance_path}")

        return model

    def _get_model(self, current_data_path: Path, feature_cols: list) -> XGBRegressor:
        """
        Loads the saved model binary or triggers auto-retraining if missing
        or if the feature schema has changed.
        """
        if not self.model_path.exists():
            print(f"[{self.label}] Model binary missing. Auto-triggering model training workflow...")
            return self.train_and_evaluate(current_data_path)

        model = joblib.load(self.model_path)
        saved_features = model.get_booster().feature_names

        if saved_features is not None and set(saved_features) != set(feature_cols):
            added = set(feature_cols) - set(saved_features)
            removed = set(saved_features) - set(feature_cols)
            print(f"[{self.label}] Feature schema changed since last training "
                  f"(saved model: {len(saved_features)} features, current data: {len(feature_cols)}). "
                  f"Added: {sorted(added) if added else 'none'}; Removed: {sorted(removed) if removed else 'none'}. "
                  f"Auto-retraining on the current schema...")
            return self.train_and_evaluate(current_data_path)

        return model

    def predict_next_hour(self, current_data_path: Path = config.FEATURE_DATASET_CSV) -> pd.DataFrame:
        """
        BACKTEST-STYLE inference using historical feature tail steps.
        """
        if not self.model_path.exists():
            print(f"[{self.label}] Model binary missing. Auto-triggering model training workflow...")
            model = self.train_and_evaluate(current_data_path)
        else:
            model = joblib.load(self.model_path)

        df = pd.read_csv(current_data_path)
        if df.empty:
            raise ValueError(f"[{self.label}] Feature dataset context is empty. Inference halted.")

        if "timestamp_utc" in df.columns:
            df = df.sort_values("timestamp_utc").reset_index(drop=True)

        X_latest, _ = self._prepare_xy(df)
        model = self._get_model(current_data_path, X_latest.columns.tolist())
        X_future = X_latest.tail(config.PREDICTION_LENGTH)

        if "timestamp_DK" in df.columns:
            time_tracks = df["timestamp_DK"].tail(config.PREDICTION_LENGTH).values
        else:
            time_tracks = [f"Horizon Step +{i + 1}" for i in range(config.PREDICTION_LENGTH)]

        predictions_log = model.predict(X_future)
        predictions = np.expm1(predictions_log)

        self._print_accuracy_banner()
        metrics = self._load_metrics()

        results = []
        for idx, (price_pred, time_stamp) in enumerate(zip(predictions, time_tracks)):
            step_minutes = (idx + 1) * 15
            row_out = {
                "Step": f"+{step_minutes} min",
                "Historical_Basis_Time_DK": time_stamp,
                f"Predicted_{self.label}_EUR": round(float(price_pred), 2)
            }
            if metrics is not None:
                row_out["Model_MAE_EUR_per_MWh"] = metrics["mae_eur_per_mwh"]
                row_out["Model_RMSE_EUR_per_MWh"] = metrics["rmse_eur_per_mwh"]
                row_out["Model_R2"] = metrics["r2"]
            results.append(row_out)

        forecast_df = pd.DataFrame(results)
        self.output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        forecast_df.to_csv(self.output_csv_path, index=False)

        return forecast_df

    def predict_next_hour_live(self, current_data_path: Path = config.FEATURE_DATASET_CSV) -> pd.DataFrame:
        """
        LIVE future inference using external forecasts (Energinet 5Min) and Day-Ahead Spot prices.
        """
        if not self.model_path.exists():
            print(f"[{self.label}] Model binary missing. Auto-triggering model training workflow...")
            model = self.train_and_evaluate(current_data_path)
        else:
            model = joblib.load(self.model_path)

        df = pd.read_csv(current_data_path)
        if df.empty:
            raise ValueError(f"[{self.label}] Feature dataset context is empty. Inference halted.")

        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        df = df.sort_values("timestamp_utc").reset_index(drop=True)

        X_hist, _ = self._prepare_xy(df)
        feature_cols = X_hist.columns.tolist()
        model = self._get_model(current_data_path, feature_cols)

        last_row = df.iloc[-1]
        last_ts = last_row["timestamp_utc"]

        forecaster = ForecastEngine()
        window_start = last_ts.strftime("%Y-%m-%dT%H:%M")
        window_end = (last_ts + pd.Timedelta(minutes=15 * config.PREDICTION_LENGTH)).strftime("%Y-%m-%dT%H:%M")

        raw_fc = forecaster.fetch_raw_forecast(window_start, window_end)
        fc_df = forecaster.prepare_forecast(raw_fc)

        raw_da = forecaster.fetch_raw_dayahead(window_start, window_end)
        da_df = forecaster.prepare_dayahead(raw_da)

        future_rows = []
        future_timestamps = []
        for i in range(1, config.PREDICTION_LENGTH + 1):
            future_ts = last_ts + pd.Timedelta(minutes=15 * i)
            future_timestamps.append(future_ts)
            row = last_row.copy()

            if not fc_df.empty:
                fc_match = fc_df[fc_df["timestamp_utc"] == future_ts]
                if not fc_match.empty:
                    offshore_val = fc_match["Offshore_Wind_Forecast"].iloc[0]
                    onshore_val = fc_match["Onshore_Wind_Forecast"].iloc[0]
                    solar_val = fc_match["Solar_Forecast"].iloc[0]

                    if "OffshoreWindPower" in row.index:
                        row["OffshoreWindPower"] = offshore_val
                    if "OnshoreWindPower" in row.index:
                        row["OnshoreWindPower"] = onshore_val
                    if "SolarPower" in row.index:
                        row["SolarPower"] = solar_val

                    if "Wind" in row.index:
                        row["Wind"] = offshore_val + onshore_val
                    if "Solar" in row.index:
                        row["Solar"] = solar_val

            if not da_df.empty:
                da_match = da_df[da_df["timestamp_utc"] == future_ts]
                if not da_match.empty and "SpotPriceEUR" in row.index:
                    row["SpotPriceEUR"] = da_match["SpotPriceEUR_Known"].iloc[0]

            local_time = future_ts.tz_convert(self.dk_tz)
            if "hour" in row.index:
                row["hour"] = local_time.hour
            if "minute" in row.index:
                row["minute"] = local_time.minute
            if "dayofweek" in row.index:
                row["dayofweek"] = local_time.dayofweek
            if "month" in row.index:
                row["month"] = local_time.month
            if "quarter" in row.index:
                row["quarter"] = (local_time.month - 1) // 3 + 1
            if "is_weekend" in row.index:
                row["is_weekend"] = int(local_time.weekday() in [5, 6])
            if "hour_sin" in row.index:
                row["hour_sin"] = np.sin(2 * np.pi * local_time.hour / 24.0)
            if "hour_cos" in row.index:
                row["hour_cos"] = np.cos(2 * np.pi * local_time.hour / 24.0)

            future_rows.append(row)

        X_future = pd.DataFrame(future_rows)[feature_cols]

        predictions_log = model.predict(X_future)
        predictions = np.expm1(predictions_log)

        self._print_accuracy_banner()
        metrics = self._load_metrics()

        results = []
        for idx, (price_pred, ts) in enumerate(zip(predictions, future_timestamps)):
            step_minutes = (idx + 1) * 15
            ts_dk = ts.tz_convert(self.dk_tz)
            row_out = {
                "Step": f"+{step_minutes} min",
                "Target_Time_DK": ts_dk.strftime("%Y-%m-%d %H:%M:%S%z"),
                f"Predicted_{self.label}_EUR": round(float(price_pred), 2)
            }
            if metrics is not None:
                row_out["Model_MAE_EUR_per_MWh"] = metrics["mae_eur_per_mwh"]
                row_out["Model_RMSE_EUR_per_MWh"] = metrics["rmse_eur_per_mwh"]
                row_out["Model_R2"] = metrics["r2"]
            results.append(row_out)

        forecast_df = pd.DataFrame(results)
        self.output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        forecast_df.to_csv(self.output_csv_path.with_name(self.output_csv_path.stem + "_live.csv"), index=False)

        return forecast_df


class UpPriceEngine(_BasePriceEngine):
    """
    Predicts Up Regulation Price based on positive ImbalancePriceEUR values.
    """

    def __init__(self):
        super().__init__(
            model_path=config.UP_PRICE_MODEL,
            output_csv_path=config.LATEST_UP_PRICE_CSV,
            label="Up_Regulation_Price"
        )

    def _extract_custom_target(self, df: pd.DataFrame) -> pd.Series:
        return df["ImbalancePriceEUR"].apply(lambda x: x if x >= 0 else 0.0)


class DownPriceEngine(_BasePriceEngine):
    """
    Predicts Down Regulation Price based on negative ImbalancePriceEUR values.
    """

    def __init__(self):
        super().__init__(
            model_path=config.DOWN_PRICE_MODEL,
            output_csv_path=config.LATEST_DOWN_PRICE_CSV,
            label="Down_Regulation_Price"
        )

    def _extract_custom_target(self, df: pd.DataFrame) -> pd.Series:
        return df["ImbalancePriceEUR"].apply(lambda x: abs(x) if x < 0 else 0.0)


if __name__ == "__main__":
    up_engine = UpPriceEngine()
    down_engine = DownPriceEngine()

    try:
        print("Executing Imbalance-Based Up-Regulation pricing inferences (backtest-style)...")
        up_forecast = up_engine.predict_next_hour()
        print(up_forecast.to_string(index=False))

        print("\nExecuting Imbalance-Based Down-Regulation pricing inferences (backtest-style)...")
        down_forecast = down_engine.predict_next_hour()
        print(down_forecast.to_string(index=False))

        print("\nExecuting Imbalance-Based Up-Regulation pricing inferences (LIVE future)...")
        up_live = up_engine.predict_next_hour_live()
        print(up_live.to_string(index=False))

        print("\nExecuting Imbalance-Based Down-Regulation pricing inferences (LIVE future)...")
        down_live = down_engine.predict_next_hour_live()
        print(down_live.to_string(index=False))

    except Exception as e:
        print(f"Price engines execution finished with log context: {e}")
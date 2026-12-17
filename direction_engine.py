import os
from pathlib import Path
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from xgboost import XGBClassifier
import joblib
import config



class DirectionEngine:
    """
    Handles training, evaluating, saving, and inference for the
    XGBoost classification model predicting the grid's Dominating Direction.
    """

    def __init__(self):
        # Hyperparameters and mappings pulled dynamically from config.py
        self.model_path = config.DIRECTION_MODEL
        self.target_col = config.TARGET_DIRECTION
        self.random_state = config.RANDOM_STATE
        self.direction_mapping = config.DIRECTION_MAPPING
        self.class_names = config.CLASS_NAMES

    def _prepare_xy(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        df = df.copy()

        if self.target_col not in df.columns:
            raise KeyError(
                f"Target column '{self.target_col}' missing from data frame."
            )

        # Clean target
        df[self.target_col] = (
            df[self.target_col].fillna("No direction").astype(str).str.strip()
        )
        y = df[self.target_col].map(self.direction_mapping)

        valid_idx = y.dropna().index
        df = df.loc[valid_idx]
        y = y.loc[valid_idx].astype(int)

        # Clean feature selection: Drop everything specified in central config
        features = [
            col for col in df.columns if col not in config.SYSTEM_EXCLUDED_COLS
        ]

        return df[features], y

    def train_and_evaluate(self, data_path: Path = config.FEATURE_DATASET_CSV) -> XGBClassifier:
        """
        Loads the engineered feature dataset, splits it sequentially
        (to prevent time-series data leakage), trains the XGBClassifier, and prints metrics.
        """
        if not data_path.exists():
            raise FileNotFoundError(f"Engineered dataset not found at {data_path}. Run FeatureEngine first.")

        print(f"Loading features for model training: {data_path}")
        df = pd.read_csv(data_path)

        X, y = self._prepare_xy(df)

        # Sequential split for time series data instead of random train_test_split
        total_rows = len(df)
        test_split_idx = int(total_rows * (1 - config.TEST_SIZE))

        X_train, X_test = X.iloc[:test_split_idx], X.iloc[test_split_idx:]
        y_train, y_test = y.iloc[:test_split_idx], y.iloc[test_split_idx:]

        print(f"Training set shape: {X_train.shape}, Test set shape: {X_test.shape}")

        # Initialize the model using configuration specifications
        model = XGBClassifier(
            objective=config.OBJECTIVE_CLASSIFICATION,
            num_class=len(self.direction_mapping),
            max_depth=config.MAX_DEPTH,
            learning_rate=config.LEARNING_RATE,
            n_estimators=config.N_ESTIMATORS,
            subsample=config.SUBSAMPLE,
            colsample_bytree=config.COLSAMPLE_BYTREE,
            min_child_weight=config.MIN_CHILD_WEIGHT,
            gamma=config.GAMMA,
            random_state=self.random_state,
            eval_metric="mlogloss"
        )

        print("Fitting XGBoost Classifier...")
        model.fit(X_train, y_train)

        # Evaluate model performance
        # 1. Direct prediction కాకుండా Probabilities తీసుకోండి
        probs = model.predict_proba(X_test)

        # 2. Normal argmax predictions (విజేత ఎవరైతే వాళ్లే)
        predictions = probs.argmax(axis=1)

        # 3. Rule: NO ACTION (Index 1) probability >= 25% ఉంటే NO ACTION గా మార్చేయ్
        no_action_probs = probs[:, 1]
        predictions[no_action_probs >= 0.30] = 1

        #y_pred = model.predict(X_test)
        y_pred = predictions
        acc = accuracy_score(y_test, y_pred)

        print("\n================ MODEL EVALUATION METRICS ================")
        print(f"Test Accuracy: {acc:.2%}")
        print("\nClassification Report:")
        # Replace numerical labels with human-readable system terms for logging
        target_names = [self.class_names[i] for i in sorted(self.class_names.keys())]
        print(classification_report(y_test, y_pred, target_names=target_names))
        print("==========================================================\n")

        # Save model matrix checkpoint to directory structure
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, self.model_path)
        importances = pd.Series(model.feature_importances_, index=X_train.columns)
        importances = importances.sort_values(ascending=False)
        importance_path = config.REPORT_DIR / "feature_importance_direction.csv"
        importances.to_csv(importance_path, header=["importance"])
        print(f"Feature importances saved to: {importance_path}")
        print(f"Saved optimized model binary directly to: {self.model_path}")

        return model

    def _get_model(self, current_data_path: Path, feature_cols: list) -> XGBClassifier:
        """
        Loads the saved model, but AUTO-RETRAINS instead of crashing whenever
        the feature schema has changed since the model was last trained (e.g.
        you added/renamed columns in feature_engine.py or forecast_engine.py).
        This removes the need to manually delete the .pkl file every time the
        schema evolves — retraining now only happens when it's actually needed.
        """
        if not self.model_path.exists():
            print(f"Model binary not detected at {self.model_path}. Initiating training loop...")
            return self.train_and_evaluate(current_data_path)

        model = joblib.load(self.model_path)
        saved_features = model.get_booster().feature_names

        if saved_features is not None and set(saved_features) != set(feature_cols):
            added = set(feature_cols) - set(saved_features)
            removed = set(saved_features) - set(feature_cols)
            print(f"[DirectionEngine] Feature schema changed since last training "
                  f"(saved model: {len(saved_features)} features, current data: {len(feature_cols)}). "
                  f"Added: {sorted(added) if added else 'none'}; Removed: {sorted(removed) if removed else 'none'}. "
                  f"Auto-retraining on the current schema...")
            return self.train_and_evaluate(current_data_path)

        return model

    def predict_next_hour(self, current_data_path: Path = config.FEATURE_DATASET_CSV) -> pd.DataFrame:
        """
        Loads the saved model and uses the latest records to project
        the dominating direction for the next 4 x 15-minute horizon blocks.
        """
        df = pd.read_csv(current_data_path)
        if df.empty:
            raise ValueError("Feature dataset is empty. Cannot perform inference.")

        # Ensure correct chronological layout
        if "timestamp_utc" in df.columns:
            df = df.sort_values("timestamp_utc").reset_index(drop=True)

        # Isolate the final 4 rows to represent the tail momentum of our time series grid
        X_latest, _ = self._prepare_xy(df)
        model = self._get_model(current_data_path, X_latest.columns.tolist())
        X_future = X_latest.tail(config.PREDICTION_LENGTH)

        # FIXED: this used to just grab the last 4 raw "timestamp_DK" values
        # already sitting in the feature dataset — i.e. whatever historical
        # timestamps the input data happened to end on. That's the LAST KNOWN
        # data time, not a projection into the future, so the displayed table
        # silently lagged behind the real clock (by however stale the feature
        # dataset was) even though the "Step +15/+30/+45/+60 min" labels
        # implied it was showing genuine future timestamps.
        #
        # Now we anchor on the single latest known timestamp in the dataset
        # and explicitly project each row forward by its Step offset, so the
        # printed time is an actual future timestamp relative to the most
        # recent data point, converted correctly into DK local time.
        if "timestamp_utc" in df.columns:
            anchor_utc = pd.to_datetime(df["timestamp_utc"]).max()
            if anchor_utc.tzinfo is None:
                anchor_utc = anchor_utc.tz_localize("UTC")
        else:
            anchor_utc = pd.Timestamp.now(tz="UTC")

        time_tracks = None  # no longer used directly; kept out to avoid confusion

        # Run classification predictions
        preds = model.predict(X_future)
        probs = model.predict_proba(X_future)

        # Build output structure matching report configurations
        results = []
        for idx, (pred_class, prob_array) in enumerate(zip(preds, probs)):
            # Extract the confidence percentage for the winner node
            confidence = prob_array[pred_class]
            readable_action = self.class_names.get(int(pred_class), "UNKNOWN ACTION")

            # Project time into the upcoming hour windows
            step_minutes = (idx + 1) * 15
            projected_dk = (anchor_utc + pd.Timedelta(minutes=step_minutes)).tz_convert(config.TIMEZONE_DK)

            results.append({
                "Step": f"+{step_minutes} min",
                "Historical_Basis_Time_DK": projected_dk.strftime("%Y-%m-%d %H:%M:%S %z"),
                "Prediction": readable_action,
                "Confidence": f"{confidence * 100:.1f} %"
            })

        forecast_df = pd.DataFrame(results)

        # Export forecast report tracking files
        config.LATEST_DIRECTION_CSV.parent.mkdir(parents=True, exist_ok=True)
        forecast_df.to_csv(config.LATEST_DIRECTION_CSV, index=False)

        return forecast_df

    def print_operator_view(self, forecast_df: pd.DataFrame) -> None:
        """Prints the operator dashboard layout exactly as requested."""
        print("\n" + "=" * 45)
        print("     FLEXTRADER DIRECTION ENGINE FORECAST     ")
        print("=" * 45)

        for _, row in forecast_df.iterrows():
            print(f"Step Window: {row['Step']}")
            print(f"Prediction:  {row['Prediction']}")
            print(f"Confidence:  {row['Confidence']}")
            print("-" * 45)


if __name__ == "__main__":
    # Standard executable orchestration hook
    engine = DirectionEngine()

    # 1. Train and save model (Can be isolated to crontab training cycles)
    # engine.train_and_evaluate()

    # 2. Extract operational predictions
    try:
        predictions = engine.predict_next_hour()
        engine.print_operator_view(predictions)
    except Exception as e:
        print(f"Inference execution paused: {e}")
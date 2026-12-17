import pandas as pd
import numpy as np
from pathlib import Path
import config
from utils import save_json, safe_float


class DecisionEngine:
    """
    Analyzes factory asset data, establishes correlation paths with grid requirements
    (Up/Down Regulation), and determines the final strategic Flexibility Decision.
    """

    def __init__(self):
        self.factory_csv = config.FACTORY_DATA_CSV
        self.feature_csv = config.FEATURE_DATASET_CSV
        self.report_csv = config.LATEST_DECISION_CSV

    def load_and_sync_data(self) -> pd.DataFrame:
        """
        Loads the engineered grid feature dataset and the factory CSV,
        converts the factory columns to match, resamples hourly to 15-min intervals,
        and merges them on the UTC timestamp.
        """
        if not self.feature_csv.exists():
            raise FileNotFoundError(
                f"Feature dataset matrix missing at: {self.feature_csv}. Execute FeatureEngine first.")

        if not self.factory_csv.exists():
            raise FileNotFoundError(f"Factory data file missing at: {self.factory_csv}. Please provide your CSV file.")

        # 1. Load input datasets
        feature_df = pd.read_csv(self.feature_csv)
        factory_df = pd.read_csv(self.factory_csv, sep=",", encoding="utf-8-sig")

        print("DEBUG factory_df shape:", factory_df.shape)
        print("DEBUG factory_df columns:", factory_df.columns.tolist())
        print("DEBUG factory_df Value stats:")
        print(factory_df["Value"].describe() if "Value" in factory_df.columns else "NO 'Value' COLUMN FOUND")

        # 2. Re-map factory columns from your specific layout (Datetime, Value) to match the internal logic
        factory_df = factory_df.rename(columns={
            "Datetime": "timestamp_utc",
            "Value": "Factory_Consumption_MW"
        })

        # NEW: sanitize the raw Value column before any downstream math. safe_float()
        # coerces garbage/missing entries to NaN instead of letting a bad row crash
        # the whole pipeline further down (e.g. inside round(float(...))).
        factory_df["Factory_Consumption_MW"] = factory_df["Factory_Consumption_MW"].apply(safe_float)
        n_bad = factory_df["Factory_Consumption_MW"].isna().sum()
        if n_bad:
            print(f"Warning: {n_bad} Factory_Consumption_MW value(s) could not be parsed and were set to NaN.")

        # Harmonize timestamp formats to datetime objects
        feature_df['timestamp_utc'] = pd.to_datetime(feature_df['timestamp_utc'])
        factory_df['timestamp_utc'] = pd.to_datetime(factory_df['timestamp_utc'])
        if factory_df['timestamp_utc'].dt.tz is None:
            factory_df['timestamp_utc'] = (
                factory_df['timestamp_utc']
                .dt.tz_localize(config.TIMEZONE_DK, ambiguous="NaT", nonexistent="shift_forward")
                .dt.tz_convert("UTC")
            )
            factory_df = factory_df.dropna(subset=['timestamp_utc'])

         # 3. Handle Time-Resolution Alignment: Up-sample Factory Hourly Data to 15-Minute Data
        factory_df = factory_df.drop_duplicates(subset=['timestamp_utc'], keep='first')
        # Set timestamp as index temporarily to allow time-series resampling
        factory_df = factory_df.set_index("timestamp_utc")
        # Resample to 15-minute periods ('15min') and fill missing intervals linearly
        factory_df = factory_df.resample("15min").interpolate(method="linear")
        factory_df = factory_df.reset_index()

        # 4. Synchronize timeseries datasets via inner join on the aligned 15-minute grid
        merged_df = pd.merge(feature_df, factory_df, on="timestamp_utc", how="inner")
        return merged_df

    def analyze_correlations(self, df: pd.DataFrame) -> dict:
        """
        Applies mathematical correlation tracking to gauge how Factory_Consumption_MW
        responds to systemic shifts in SatisfiedDemand and ImbalancePriceEUR.

        Computes TWO versions:
          - Full-history correlation: across the entire matched dataset (e.g. a
            full year). Stable, but can dilute a real recent pattern if the
            factory's behavior has shifted across seasons.
          - Recent-window correlation: only the last N hours (config.CORRELATION_WINDOW_HOURS,
            default 4). This is what actually drives the strategic decision below,
            since it reflects how the factory behaves RIGHT NOW, not a diluted
            days/weeks-long average.
        """
        print("\n--- Initiating Strategic Correlation Analysis ---")

        # Verify required analytical tracks exist in the current data frame matrix
        required_cols = ["Factory_Consumption_MW", "SatisfiedDemand", "ImbalancePriceEUR"]
        for col in required_cols:
            if col not in df.columns:
                raise KeyError(f"Required column missing from merged data grid: {col}")

        # --- Full-history correlation (unchanged, kept for reference/audit) ---
        corr_matrix = df[required_cols].corr()
        corr_matrix.to_csv(config.CORRELATION_MATRIX_CSV)
        print(f"Correlation matrix successfully exported to: {config.CORRELATION_MATRIX_CSV}")

        full_demand = corr_matrix.loc["Factory_Consumption_MW", "SatisfiedDemand"]
        full_imbalance = corr_matrix.loc["Factory_Consumption_MW", "ImbalancePriceEUR"]

        # --- Recent-window correlation (drives the actual decision) ---
        # CHANGED: window is now defined in HOURS instead of days, since the
        # factory's behavior can shift within a single day and a multi-day/week
        # window was diluting the signal down to "No Correlation" almost every run.
        window_hours = getattr(config, "CORRELATION_WINDOW_HOURS", 4)
        max_ts = df["timestamp_utc"].max()
        window_start = max_ts - pd.Timedelta(hours=window_hours)
        recent_df = df[df["timestamp_utc"] >= window_start]

        # Minimum row count needed for a correlation to mean anything at all.
        # At 15-min resolution, 4 hours = 16 rows, so 3 is a hard floor just to
        # avoid a divide-by-zero / undefined corr, not a claim of statistical power.
        min_rows_required = 3

        if len(recent_df) < min_rows_required:
            print(f"Warning: only {len(recent_df)} rows in the last {window_hours} hour(s) — "
                  f"too few for a reliable recent correlation. Falling back to full-history values.")
            recent_demand, recent_imbalance = full_demand, full_imbalance
        else:
            recent_corr_matrix = recent_df[required_cols].corr()
            recent_demand = recent_corr_matrix.loc["Factory_Consumption_MW", "SatisfiedDemand"]
            recent_imbalance = recent_corr_matrix.loc["Factory_Consumption_MW", "ImbalancePriceEUR"]
            recent_path = config.REPORT_DIR / "recent_correlation_matrix.csv"
            recent_corr_matrix.to_csv(recent_path)
            print(f"Recent ({window_hours}-hour) correlation matrix exported to: {recent_path}")

        print(f"[Full-history, n={len(df)}]  Demand corr: {full_demand:.4f}   Imbalance corr: {full_imbalance:.4f}")
        print(f"[Last {window_hours} hour(s), n={len(recent_df)}]  Demand corr: {recent_demand:.4f}   "
              f"Imbalance corr: {recent_imbalance:.4f}")

        return {
            "factory_vs_demand": recent_demand,
            "factory_vs_imbalance": recent_imbalance,
            "factory_vs_demand_full_history": full_demand,
            "factory_vs_imbalance_full_history": full_imbalance,
            "window_hours": window_hours,
            "recent_row_count": len(recent_df),
        }

    def generate_flexibility_decision(self, df: pd.DataFrame, correlations: dict) -> pd.DataFrame:
        """
        Applies domain business logic to generate a flexible market action plan:
        1. Strong/Moderate Positive Demand Correlation -> Up-Regulation capability (Load Reduction).
        2. Strong/Moderate Negative Imbalance Price Correlation -> Down-Regulation capability (Load Increase).
        """
        print("\n--- Compiling Factory Flexibility Strategy Decision ---")

        f_demand_corr = correlations["factory_vs_demand"]
        f_price_corr = correlations["factory_vs_imbalance"]
        window_hours = correlations.get("window_hours", 4)

        demand_label = self.classify_correlation(f_demand_corr)
        price_label = self.classify_correlation(f_price_corr)

        print(f"Factory Consumption vs Grid Demand Correlation (last {window_hours}h): {f_demand_corr:.4f} ({demand_label})")
        print(f"Factory Consumption vs Imbalance Price Correlation (last {window_hours}h): {f_price_corr:.4f} ({price_label})")
        print(f"  [for reference, full-history: demand={correlations.get('factory_vs_demand_full_history', float('nan')):.4f}, "
              f"imbalance={correlations.get('factory_vs_imbalance_full_history', float('nan')):.4f}]")

        recommended_market = "NO ACTION"
        action_details = "No statistically strong system pattern or actionable correlation detected."

        # Logic 1: Up-regulation Eligibility — Strong or Moderate positive demand correlation
        # (Factory consumption rises as grid constraints peak. High power prices = optimize via shedding load)
        if demand_label in ("Strong Positive", "Moderate Positive"):
            recommended_market = "UP REGULATION MARKET (Balancing BSP)"
            action_details = (
                f"Factory load exhibits a {demand_label.lower()} correlation (+{f_demand_corr:.2f}) with system demand. "
                f"This implies the asset is consuming heavily during peak grid scarcity and high prices. "
                f"Action: Register as a BSP and submit Up-Regulation bids to monetize asset load shedding.")

        # Logic 2: Down-regulation Eligibility — Strong or Moderate negative price correlation
        # (Factory consumption rises as imbalance prices turn negative. Excess grid supply = optimize via increasing load)
        elif price_label in ("Strong Negative", "Moderate Negative"):
            recommended_market = "DOWN REGULATION MARKET (Balancing BSP)"
            action_details = (
                f"Factory load exhibits a {price_label.lower()} inverse relationship ({f_price_corr:.2f}) with imbalance prices. "
                f"This implies the asset consumes power when the grid is oversupplied and prices collapse. "
                f"Action: Register as a BSP and submit Down-Regulation bids to be paid to absorb surplus energy.")

        # Isolate the latest 4 intervals representing the upcoming hour forecast horizon
        latest_rows = df.tail(config.PREDICTION_LENGTH)

        results = []
        for idx, row in latest_rows.iterrows():
            # FIXED: previously fell back to str(row["timestamp_utc"]) whenever
            # a "timestamp_DK" column wasn't present — that prints raw UTC while
            # the column header/label claims it's DK time. Now it actually
            # converts timestamp_utc -> Europe/Copenhagen (config.TIMEZONE_DK)
            # whenever a real DK column isn't already there.
            if "timestamp_DK" in row and pd.notna(row["timestamp_DK"]):
                time_dk = row["timestamp_DK"]
            else:
                ts_utc = row["timestamp_utc"]
                if ts_utc.tzinfo is None:
                    ts_utc = ts_utc.tz_localize("UTC")
                time_dk = ts_utc.tz_convert(config.TIMEZONE_DK).strftime("%Y-%m-%d %H:%M:%S %Z")
            # NEW: safe_float guards against a NaN/garbage Factory_Consumption_MW
            # value reaching round(float(...)) and crashing this loop.
            current_consumption = safe_float(row["Factory_Consumption_MW"])

            results.append({
                "Timestamp_DK": time_dk,
                "Current_Factory_Load_MW": round(current_consumption, 2) if current_consumption == current_consumption else None,
                "Recommended_Market": recommended_market,
                "Strategic_Action": action_details,
                "Demand_Correlation": round(f_demand_corr, 4),
                "Demand_Correlation_Label": demand_label,
                "Price_Correlation": round(f_price_corr, 4),
                "Price_Correlation_Label": price_label
            })

        decision_df = pd.DataFrame(results)
        decision_df.to_csv(self.report_csv, index=False)
        print(f"Operational flexibility decision matrix written to: {self.report_csv}")


        return decision_df

    def generate_integrated_decision(self) -> pd.DataFrame:
        """
        Merges the direction forecast, up-price forecast, and down-price forecast
        on the shared 'Step' horizon, then applies battery constraints to produce
        a concrete per-15-min bid: action, price, and quantity.
        """
        print("\n--- Compiling Integrated Forecast-Based Bid Decision ---")

        # FIXED: price_engine.py writes TWO different files per side:
        #   - config.LATEST_UP_PRICE_CSV / LATEST_DOWN_PRICE_CSV -> backtest-style,
        #     built from predict_next_hour(), using historical/actual data labeled
        #     as if it were a future step. NOT a real forecast.
        #   - the same path with "_live" appended to the stem -> the genuine
        #     future forecast from predict_next_hour_live(), using real wind/solar
        #     forecasts and day-ahead prices for the actual future timestamps.
        # This method was reading the backtest-style files, so the tactical bid
        # plan showed stale/historical prices instead of real future ones.
        up_price_path = config.LATEST_UP_PRICE_CSV.with_name(
            config.LATEST_UP_PRICE_CSV.stem + "_live.csv")
        down_price_path = config.LATEST_DOWN_PRICE_CSV.with_name(
            config.LATEST_DOWN_PRICE_CSV.stem + "_live.csv")

        for path in [config.LATEST_DIRECTION_CSV, up_price_path, down_price_path]:
            if not Path(path).exists():
                raise FileNotFoundError(
                    f"Forecast file missing at: {path}. Run direction_engine.py and "
                    f"price_engine.py's predict_next_hour_live() methods first.")

        direction_df = pd.read_csv(config.LATEST_DIRECTION_CSV)
        up_df = pd.read_csv(up_price_path)
        down_df = pd.read_csv(down_price_path)

        # Merge all three on the shared Step horizon
        merged = direction_df.merge(
            up_df[["Step", "Predicted_Up_Regulation_Price_EUR"]], on="Step", how="left"
        ).merge(
            down_df[["Step", "Predicted_Down_Regulation_Price_EUR"]], on="Step", how="left"
        )

        # Parse "44.5 %" style strings into a numeric confidence value
        merged["Confidence_Pct"] = (
            merged["Confidence"].astype(str).str.replace("%", "", regex=False).str.strip().astype(float)
        )

        battery_power_mw = getattr(config, "BATTERY_MAX_POWER_MW", 0.0)
        battery_capacity_mwh = getattr(config, "BATTERY_CAPACITY_MWH", 0.0)

        # Max MW deliverable in a 15-min step without exceeding battery energy capacity
        max_mw_by_energy = battery_capacity_mwh / 0.25  # 15 min = 0.25 h
        step_bid_capacity_mw = min(battery_power_mw, max_mw_by_energy)

        results = []
        for _, row in merged.iterrows():
            prediction = row["Prediction"]

            if prediction == "UP REGULATION":
                bid_price = row["Predicted_Up_Regulation_Price_EUR"]
                bid_qty_mw = step_bid_capacity_mw
                action = "BID UP-REGULATION (discharge/reduce load)"
            elif prediction == "DOWN REGULATION":
                bid_price = row["Predicted_Down_Regulation_Price_EUR"]
                bid_qty_mw = step_bid_capacity_mw
                action = "BID DOWN-REGULATION (charge/increase load)"
            else:
                bid_price = None
                bid_qty_mw = 0.0
                action = "NO BID"

            # CHANGED: header now says UTC, so we actually convert the DK-local
            # string (e.g. "2026-07-24 08:00:00+0200") into true UTC instead of
            # just relabeling the same DK string — otherwise the header would
            # claim UTC while the value still carried a +0200 offset.
            basis_dk = pd.to_datetime(row["Historical_Basis_Time_DK"])
            basis_utc = basis_dk.tz_convert("UTC") if basis_dk.tzinfo is not None else basis_dk.tz_localize("UTC")

            results.append({
                "Step": row["Step"],
                "Historical_Basis_Time_UTC": basis_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
                "Predicted_Direction": prediction,
                "Direction_Confidence_Pct": row["Confidence_Pct"],
                "Recommended_Action": action,
                "Bid_Price_EUR_per_MWh": round(bid_price, 2) if bid_price is not None else None,
                "Bid_Quantity_MW": round(bid_qty_mw, 2)
            })

        decision_df = pd.DataFrame(results)
        integrated_path = config.REPORT_DIR / "latest_integrated_decision.csv"
        decision_df.to_csv(integrated_path, index=False)
        print(f"Integrated bid decision written to: {integrated_path}")

        return decision_df

    def classify_correlation(self,value: float) -> str:
        if value >= 0.75:
            return "Strong Positive"
        elif 0.5 <= value < 0.75:
            return "Moderate Positive"
        elif 0.25 <= value < 0.5:
            return "Weak Positive"
        elif -0.25 <= value < 0.25:
            return "No Correlation"
        elif -0.5 <= value < -0.25:
            return "Weak Negative"
        elif -0.75 <= value < -0.5:
            return "Moderate Negative"
        else:
            return "Strong Negative"



    def run_engine(self):
        """Orchestrates sequential data reading, statistical testing, and decision building."""
        try:
            df = self.load_and_sync_data()
            correlations = self.analyze_correlations(df)
            decision_df = self.generate_flexibility_decision(df, correlations)
            integrated_df = self.generate_integrated_decision()
            correlations_used_hours = correlations.get("window_hours", 4)
            # Print the operator dashboard panel
            print("\n" + "=" * 75)
            print("             FLEXTRADER FACTORY FLEXIBILITY OPERATOR DASHBOARD             ")
            print("=" * 75)
            print(f"STRATEGIC ASSET FIT (last {correlations_used_hours}-hour correlation):  {decision_df['Recommended_Market'].iloc[0]}")
            print(f"  -> {decision_df['Strategic_Action'].iloc[0]}")
            print(f"  -> This reflects whether Factory_Consumption_MW has RECENTLY tracked")
            print(f"     grid demand/price closely enough to register as a dedicated BSP asset.")
            print(f"     It updates every run, as the recent window shifts forward.")
            print("=" * 75 + "\n")
            print("TACTICAL NEXT-HOUR BID PLAN (real-time forecast, independent of the above):")
            print(integrated_df.to_string(index=False))
            print("=" * 75 + "\n")

            return decision_df
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Critical execution fault triggered inside Decision Engine: {e}")
            return pd.DataFrame()


if __name__ == "__main__":
    engine = DecisionEngine()
    engine.run_engine()
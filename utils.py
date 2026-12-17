import json
from pathlib import Path
from typing import Any, Dict
import pandas as pd

def make_excel_safe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Excel does not support timezone-aware datetime columns.
    Convert timezone-aware timestamps to timezone-naive UTC before writing.
    """
    df_safe = df.copy()
    for col in df_safe.columns:
        if isinstance(df_safe[col].dtype, pd.DatetimeTZDtype):
            df_safe[col] = df_safe[col].dt.tz_convert("UTC").dt.tz_localize(None)
        elif df_safe[col].dtype == "object":
            non_null = df_safe[col].dropna()
            if not non_null.empty:
                first_value = non_null.iloc[0]
                if hasattr(first_value, "tzinfo") and first_value.tzinfo is not None:
                    df_safe[col] = (
                        pd.to_datetime(df_safe[col], utc=True, errors="coerce")
                        .dt.tz_convert("UTC")
                        .dt.tz_localize(None)
                    )
    return df_safe

def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)

def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except Exception:
        return default
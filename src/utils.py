import json
import os
from datetime import datetime

import pandas as pd


def print_section_header(title: str) -> None:
    line = "-" * 80
    print(f"\n{line}\n{title}\n{line}")


def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Le fichier {path} n'existe pas.")
    return pd.read_csv(path)


def analyze_missing_values(df: pd.DataFrame) -> dict:
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df) * 100).round(2) if len(df) else missing_count * 0

    return {
        "total_rows": int(len(df)),
        "missing_by_column": {
            col: {
                "count": int(missing_count[col]),
                "percent": float(missing_pct[col])
            }
            for col in df.columns
        },
    }


def get_data_summary(df: pd.DataFrame) -> dict:
    summary = {
        "shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "head": df.head(5).to_dict(orient="records"),
    }

    numeric_df = df.select_dtypes(include="number")
    if not numeric_df.empty:
        desc = numeric_df.describe().to_dict()
        summary["numeric_describe"] = {
            stat: {col: float(val) for col, val in cols.items()}
            for stat, cols in desc.items()
        }
    else:
        summary["numeric_describe"] = {}

    return summary


def save_summary_to_json(summary: dict, output_path: str = "data/summary/summary.json") -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "summary": summary,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return output_path

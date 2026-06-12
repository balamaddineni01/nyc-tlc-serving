import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.base import BaseEstimator, TransformerMixin

sys.path.insert(0, str(Path(__file__).parent))
from features import FEATURE_COLS, build_label


from features import FEATURE_COLS, build_label, TaxiFeatureTransformer
   
def fit(self, X, y=None):
        return self  # nothing to learn

def transform(self, df):
        import pandas as pd
        df = df.copy()
        df["tpep_pickup_datetime"]  = pd.to_datetime(df["tpep_pickup_datetime"])
        df["tpep_dropoff_datetime"] = pd.to_datetime(df["tpep_dropoff_datetime"])
        df["hour_of_day"] = df["tpep_pickup_datetime"].dt.hour
        df["day_of_week"] = df["tpep_pickup_datetime"].dt.dayofweek
        df["trip_duration_minutes"] = (
            df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
        ).dt.total_seconds() / 60.0
        df["passenger_count"] = df["passenger_count"].fillna(1).astype(int)
        df["RatecodeID"]      = df["RatecodeID"].fillna(1).astype(int)
        df["extra"]           = df["extra"].fillna(0.0)
        df["mta_tax"]         = df["mta_tax"].fillna(0.5)
        df["tolls_amount"]    = df["tolls_amount"].fillna(0.0)
        df["trip_distance"]   = df["trip_distance"].clip(0, 100)
        df["fare_amount"]     = df["fare_amount"].clip(0, 500)
        df["trip_duration_minutes"] = df["trip_duration_minutes"].clip(0, 300)
        df["PULocationID"] = df["PULocationID"].astype(int)
        df["DOLocationID"] = df["DOLocationID"].astype(int)
        return df[FEATURE_COLS]


def train(data_path, model_path, sample=None):
    print("[train] Loading data...")
    df = pd.read_parquet(data_path)
    df = df[df["payment_type"] == 1].copy()
    df = df[df["fare_amount"] > 0].copy()
    print(f"[train] Rows after filter: {len(df):,}")

    if sample and sample < len(df):
        df = df.sample(n=sample, random_state=42)

    y = build_label(df)
    # align df to label [build_label drops fare_amount==0 rows]
    df = df.loc[y.index]

    print(f"[train] High-tip rate: {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=0.2, random_state=42, stratify=y
    )


    # When saved to disk, both steps are bundled together.
    # Loading the joblib file giving the full pipeline no separate
    # features.py needed at inference time.
    pipeline = Pipeline([
        ("transformer", TaxiFeatureTransformer()),
       ("classifier",  HistGradientBoostingClassifier(
    max_iter=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42,
    class_weight={0: 2, 1: 1},
))
    ])

    print("[train] Fitting pipeline...")
    pipeline.fit(X_train, y_train)

    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print(f"\nAccuracy: {acc:.4f}  ROC-AUC: {auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["low_tip", "high_tip"]))

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    print(f"[train] Pipeline saved -> {model_path}")

    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "accuracy": round(acc, 4),
        "roc_auc": round(auc, 4),
        "target": "high_tip (tip/fare >= 0.20)",
        "model": "HistGradientBoostingClassifier in sklearn Pipeline",
        "feature_cols": FEATURE_COLS,
    }
    Path(model_path).with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[train] Metadata saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default="data/yellow_tripdata_2024-01.parquet")
    parser.add_argument("--model",  default="models/model.joblib")
    parser.add_argument("--sample", type=int, default=100_000)
    args = parser.parse_args()
    train(args.data, args.model, args.sample)
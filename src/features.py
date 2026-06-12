import pandas as pd

FEATURE_COLS = [
    "trip_distance", "passenger_count", "PULocationID", "DOLocationID", "RatecodeID", "fare_amount", 
    "extra", "mta_tax", "tolls_amount",
    "hour_of_day", "day_of_week", "trip_duration_minutes",
]

def build_features(df):
    df=df.copy()
    df["tpep_pickup_datetime"]= pd.to_datetime(df["tpep_pickup_datetime"])
    df["tpep_dropoff_datetime"] = pd.to_datetime(df["tpep_dropoff_datetime"]) ## tpep- Taxicab passenger Enhancement program
    df["hour_of_day"] = df["tpep_pickup_datetime"].dt.hour
    df["day_of_week"]=df["tpep_pickup_datetime"].dt.dayofweek
    df["trip_duration_minutes"]= (
        df["tpep_dropoff_datetime"]-df["tpep_pickup_datetime"]
    ).dt.total_seconds()/60.0
    df["passenger_count"]=df["passenger_count"].fillna(1).astype(int)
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

def build_label(df):
    # High tip = tip is at least 20% of the fare amount
#changin from the 95% tipped or not to a different kind og problem
    df = df.copy()
    df = df[df["fare_amount"] > 0]  
    return (df["tip_amount"] / df["fare_amount"] >= 0.20).astype(int)


# uvicorn not able to find the this, so fixed it
from sklearn.base import BaseEstimator, TransformerMixin

class TaxiFeatureTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, df):
        return build_features(df)
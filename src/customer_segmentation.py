import os
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "customer_behavior.csv")

FEATURE_COLUMNS = ["age", "recency_days", "frequency", "avg_order_value", "tenure_years"]


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(subset=FEATURE_COLUMNS)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    features = df[FEATURE_COLUMNS]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    return pd.DataFrame(scaled, columns=FEATURE_COLUMNS), scaler


def cluster_customers(feature_df: pd.DataFrame, n_clusters: int = 4) -> KMeans:
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    model.fit(feature_df)
    return model


def summarize_clusters(df: pd.DataFrame) -> pd.DataFrame:
    summary = df.groupby("segment")[FEATURE_COLUMNS + ["total_spend"]].mean().round(2)
    summary["count"] = df.groupby("segment").size()
    return summary.sort_index()


def main() -> None:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found. Run data/generate_customer_data.py first to create {DATA_PATH}."
        )

    df = load_data(DATA_PATH)
    df = preprocess(df)
    features, scaler = build_features(df)
    model = cluster_customers(features, n_clusters=4)
    df["segment"] = model.labels_

    print("Customer segmentation complete. Segment distribution:")
    print(df["segment"].value_counts().sort_index())
    print("\nCluster summary:")
    print(summarize_clusters(df))

    preview = df.sort_values("segment").head(10)
    print("\nSample customers by segment:")
    print(preview[["customer_id", "age", "gender", "region", "recency_days", "frequency", "avg_order_value", "total_spend", "tenure_years", "segment"]])


if __name__ == "__main__":
    main()

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def generate_customer_data(n_customers: int = 500, random_state: int = 42) -> pd.DataFrame:
    np.random.seed(random_state)

    ages = np.clip(np.random.normal(loc=38, scale=10, size=n_customers).astype(int), 18, 70)
    annual_income = np.clip(np.random.normal(loc=65000, scale=20000, size=n_customers), 20000, 150000).round(0)
    recency = np.clip(np.random.exponential(scale=30, size=n_customers).astype(int), 1, 365)
    frequency = np.clip(np.random.poisson(lam=5, size=n_customers), 1, None)

    avg_order_value = np.clip(np.random.normal(loc=120, scale=55, size=n_customers), 15, 600)
    monetary_value = (frequency * avg_order_value).round(2)

    customer_ids = [f"CUST{1000 + i}" for i in range(n_customers)]

    df = pd.DataFrame(
        {
            "CustomerID": customer_ids,
            "Age": ages,
            "Annual_Income": annual_income,
            "Recency": recency,
            "Frequency": frequency,
            "Monetary_Value": monetary_value,
        }
    )
    return df


def scale_features(df: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[feature_columns])
    return scaled


def fit_kmeans(scaled_features: np.ndarray, n_clusters: int = 4, random_state: int = 42) -> KMeans:
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    model.fit(scaled_features)
    return model


def build_segment_summary(df: pd.DataFrame, label_column: str = "Segment") -> pd.DataFrame:
    summary = (
        df.groupby(label_column)
        [["Age", "Annual_Income", "Recency", "Frequency", "Monetary_Value"]]
        .mean()
        .round(2)
        .assign(Count=lambda x: df.groupby(label_column).size())
        .reset_index()
    )
    return summary


def name_clusters(summary: pd.DataFrame) -> dict[int, str]:
    avg_income = summary["Annual_Income"].mean()
    avg_recency = summary["Recency"].mean()
    avg_frequency = summary["Frequency"].mean()
    avg_monetary = summary["Monetary_Value"].mean()

    cluster_names: dict[int, str] = {}

    for _, row in summary.iterrows():
        segment = int(row["Segment"])
        high_value = row["Monetary_Value"] >= avg_monetary and row["Frequency"] >= avg_frequency
        low_recency = row["Recency"] <= avg_recency
        high_income = row["Annual_Income"] >= avg_income
        low_value = row["Monetary_Value"] < avg_monetary and row["Frequency"] < avg_frequency
        high_recency = row["Recency"] > avg_recency

        if high_value and low_recency:
            cluster_names[segment] = "Champions"
        elif high_income and high_value:
            cluster_names[segment] = "High Value Customers"
        elif low_value and high_recency:
            cluster_names[segment] = "Churn Risks"
        elif low_value and not low_recency:
            cluster_names[segment] = "New Customers"
        else:
            cluster_names[segment] = "Potential Loyalists"

    return cluster_names


def print_cluster_insights(summary: pd.DataFrame, cluster_names: dict[int, str]) -> None:
    print("Customer Segmentation Summary:\n")
    for _, row in summary.iterrows():
        segment = int(row["Segment"])
        cluster_name = cluster_names.get(segment, f"Segment {segment}")
        print(f"Cluster {segment}: {cluster_name}")
        print(f"  Average Age: {row['Age']}")
        print(f"  Average Annual Income: ${row['Annual_Income']:,}")
        print(f"  Average Recency (days): {row['Recency']}")
        print(f"  Average Frequency: {row['Frequency']}")
        print(f"  Average Monetary Value: ${row['Monetary_Value']:,}")
        print(f"  Customers in cluster: {int(row['Count'])}")

        if cluster_name == "Champions":
            print("  Marketing strategies:")
            print("    1. Reward top buyers with VIP promotions and early access to new products.")
            print("    2. Use loyalty bundles and referral incentives to keep them active.")
        elif cluster_name == "High Value Customers":
            print("  Marketing strategies:")
            print("    1. Offer premium service upgrades and exclusive high-margin product recommendations.")
            print("    2. Send personalized retention offers with top-tier discounts.")
        elif cluster_name == "Churn Risks":
            print("  Marketing strategies:")
            print("    1. Re-engage with win-back campaigns, abandoned cart reminders, and reactivation coupons.")
            print("    2. Highlight fresh products and urgency-based promotions to reduce churn.")
        elif cluster_name == "New Customers":
            print("  Marketing strategies:")
            print("    1. Grow loyalty with onboarding emails, welcome discounts, and product education.")
            print("    2. Encourage repeat purchases with targeted cross-sell offers.")
        else:
            print("  Marketing strategies:")
            print("    1. Drive higher spend with tailored product bundles based on recent behavior.")
            print("    2. Improve retention with milestone rewards and personalized follow-up campaigns.")

        print()


def plot_segments(df: pd.DataFrame, label_column: str = "Segment") -> None:
    sns.set(style="whitegrid", palette="tab10")

    plt.figure(figsize=(10, 6))
    scatter = sns.scatterplot(
        data=df,
        x="Frequency",
        y="Monetary_Value",
        hue=label_column,
        palette="tab10",
        alpha=0.8,
        edgecolor="w",
        s=100,
    )
    scatter.set_title("Customer Segments: Frequency vs Monetary Value")
    scatter.set_xlabel("Frequency (Total Purchases)")
    scatter.set_ylabel("Monetary Value ($)")
    plt.legend(title="Segment", loc="upper left")
    plt.tight_layout()

    plt.figure(figsize=(8, 5))
    income_summary = df.groupby(label_column)["Annual_Income"].mean().sort_index().reset_index()
    bar = sns.barplot(
        data=income_summary,
        x=label_column,
        y="Annual_Income",
        hue=label_column,
        dodge=False,
        palette="tab10",
    )
    if bar.get_legend() is not None:
        bar.get_legend().remove()
    bar.set_title("Average Annual Income by Customer Segment")
    bar.set_xlabel("Segment")
    bar.set_ylabel("Average Annual Income ($)")
    for index, value in enumerate(income_summary["Annual_Income"]):
        bar.text(index, value + 1000, f"${value:,.0f}", ha="center")
    plt.tight_layout()

    plt.show()


def main() -> None:
    df = generate_customer_data()
    features = ["Age", "Annual_Income", "Recency", "Frequency", "Monetary_Value"]
    scaled_features = scale_features(df, features)
    kmeans = fit_kmeans(scaled_features, n_clusters=4)
    df["Segment"] = kmeans.labels_

    segment_summary = build_segment_summary(df)
    cluster_names = name_clusters(segment_summary)
    segment_summary["Segment_Name"] = segment_summary["Segment"].map(cluster_names)

    print_cluster_insights(segment_summary, cluster_names)
    plot_segments(df)


if __name__ == "__main__":
    main()

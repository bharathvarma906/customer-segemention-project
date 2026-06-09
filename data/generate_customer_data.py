import os
import numpy as np
import pandas as pd

OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "customer_behavior.csv")

np.random.seed(42)

n_customers = 500

ages = np.random.normal(loc=40, scale=12, size=n_customers).astype(int)
ages = np.clip(ages, 18, 75)

genders = np.random.choice(["Male", "Female", "Other"], size=n_customers, p=[0.47, 0.47, 0.06])
regions = np.random.choice(["North", "South", "East", "West"], size=n_customers, p=[0.25, 0.25, 0.25, 0.25])

frequency = np.random.poisson(lam=5, size=n_customers)
frequency = np.clip(frequency, 1, None)

average_order_value = np.random.normal(loc=80, scale=35, size=n_customers)
average_order_value = np.clip(average_order_value, 10, 250)

total_spend = frequency * average_order_value
recency = np.random.exponential(scale=30, size=n_customers).astype(int)
recency = np.clip(recency, 1, 180)

tenure = np.random.uniform(0.5, 10.0, size=n_customers).round(1)

preferred_category = np.random.choice(
    ["Electronics", "Apparel", "Home & Garden", "Beauty", "Sports"],
    size=n_customers,
    p=[0.2, 0.25, 0.2, 0.18, 0.17],
)

customer_ids = [f"CUST{1000 + i}" for i in range(n_customers)]

customers = pd.DataFrame({
    "customer_id": customer_ids,
    "age": ages,
    "gender": genders,
    "region": regions,
    "recency_days": recency,
    "frequency": frequency,
    "avg_order_value": average_order_value.round(2),
    "total_spend": total_spend.round(2),
    "tenure_years": tenure,
    "preferred_category": preferred_category,
})

customers.to_csv(OUTPUT_PATH, index=False)
print(f"Generated dataset with {len(customers)} customers at: {OUTPUT_PATH}")

"""Run python prepare_demo.py before python day_3.py for synthetic EDA."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
distance = rng.uniform(5, 500, 240)
data = pd.DataFrame({
    "distance_km": distance,
    "order_value": [f"INR {n:,}" for n in rng.integers(200, 8000, 240)],
    "customer_city": rng.choice(["Mysuru", "Bengaluru"], 240),
    "warehouse_zone": rng.choice(list("ABCDE"), 240),
    "product_category": rng.choice(["Books", "Games", None], 240),
    "courier_partner": rng.choice(["Local", "Express"], 240),
    "payment_mode": rng.choice(["Card", "Cash"], 240),
    "is_delayed": (distance + rng.normal(0, 90, 240) > 350).astype(int)
})
data.loc[0, "distance_km"] = np.nan
path = Path(__file__).with_name("internB_delivery_delays.csv")
pd.concat([data, data.iloc[:2]]).to_csv(path, index=False, mode="x")
print("Created synthetic delivery data with missing values and duplicates", path)

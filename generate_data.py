"""
generate_data.py
----------------
Creates a realistic, synthetic Indian housing dataset (houses_data.csv).

Why synthetic?  Real datasets are messy and often huge.  Here we *design* the
rules of the market ourselves (bigger area = higher price, Tier 1 city = higher
price, older house = lower price, ...) and then add random noise and a few
outliers, so the ML models have a real pattern to learn.

Run:  python generate_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

TIERS = ["Tier 1", "Tier 2", "Tier 3"]
FURNISHING = ["Unfurnished", "Semi-Furnished", "Furnished"]

# Approximate base price per sq.ft in Rs, by city tier
RATE_PER_SQFT = {"Tier 1": 8500, "Tier 2": 5200, "Tier 3": 3200}

# Price multiplier for the furnishing level
FURNISHING_MULT = {"Unfurnished": 1.00, "Semi-Furnished": 1.06, "Furnished": 1.12}

# Flat bonus (in lakhs) for having parking, by tier (parking is more valuable in big cities)
PARKING_BONUS = {"Tier 1": 4.0, "Tier 2": 2.5, "Tier 3": 1.5}


def generate_dataset(n_rows: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Return a DataFrame with n_rows synthetic house records."""
    rng = np.random.default_rng(seed)  # seed => same data every time (reproducible)

    # ---- 1. Generate the independent features -------------------------------
    city_tier = rng.choice(TIERS, size=n_rows, p=[0.40, 0.35, 0.25])

    # Area follows a log-normal curve: many small/medium flats, few huge ones
    area = rng.lognormal(mean=np.log(1150), sigma=0.38, size=n_rows)
    area = (np.clip(area, 400, 4500) / 10).round() * 10  # round to nearest 10 sqft

    # Bedrooms depend on area (about 1 bedroom per 650 sqft) plus some randomness
    bedrooms = np.clip(np.round(area / 650 + rng.normal(0, 0.6, n_rows)), 1, 5)

    # Bathrooms are usually close to the number of bedrooms
    bathrooms = np.clip(bedrooms + rng.integers(-1, 2, n_rows), 1, 5)

    # Balconies: 0 to 3, but never more than the bedrooms
    balcony = np.minimum(rng.integers(0, 4, n_rows), bedrooms)

    age = rng.integers(0, 36, n_rows)        # age of property: 0 - 35 years
    floor = rng.integers(0, 31, n_rows)      # floor number: 0 (ground) - 30
    parking = rng.binomial(1, 0.65, n_rows)  # 65% of houses have parking
    furnishing = rng.choice(FURNISHING, size=n_rows, p=[0.40, 0.38, 0.22])

    # Distance from city centre: Tier 1 houses are closer on average
    dist_scale = np.select(
        [city_tier == "Tier 1", city_tier == "Tier 2"], [3.0, 4.5], default=6.0
    )
    distance = np.clip(rng.gamma(shape=2.0, scale=dist_scale), 0.5, 40).round(1)

    # ---- 2. Compute the "true" price using sensible market rules -----------
    rate = np.array([RATE_PER_SQFT[t] for t in city_tier])
    price = area * rate / 100_000                      # base price in Lakhs

    price *= np.array([FURNISHING_MULT[f] for f in furnishing])  # furnishing premium
    price *= np.clip(1 - 0.013 * age, 0.60, 1.0)                 # older = cheaper
    price *= np.exp(-0.018 * distance)                           # far from centre = cheaper
    price *= 1 + 0.004 * np.minimum(floor, 15)                   # higher floor = slightly costlier

    # Flat additions (in lakhs) for amenities
    price += bedrooms * 2.5 + bathrooms * 1.5 + balcony * 1.0
    price += parking * np.array([PARKING_BONUS[t] for t in city_tier])

    # ---- 3. Add random noise (+/- ~6%) and a few outliers -------------------
    price *= rng.normal(1.0, 0.06, n_rows)

    outlier_idx = rng.choice(n_rows, size=20, replace=False)
    price[outlier_idx] *= rng.choice([0.55, 0.60, 1.70, 2.00], size=20)  # bargains / luxury

    price = np.clip(price, 8, None).round(2)  # no house cheaper than 8 lakhs

    # ---- 4. Put everything in a DataFrame -----------------------------------
    return pd.DataFrame(
        {
            "area_sqft": area.astype(int),
            "bedrooms": bedrooms.astype(int),
            "bathrooms": bathrooms.astype(int),
            "balcony": balcony.astype(int),
            "age_of_property_years": age,
            "floor_number": floor,
            "parking": parking,
            "furnishing": furnishing,
            "city_tier": city_tier,
            "distance_to_city_center_km": distance,
            "price_lakhs": price,
        }
    )


if __name__ == "__main__":
    out_path = Path(__file__).parent / "houses_data.csv"
    data = generate_dataset()
    data.to_csv(out_path, index=False)
    print(f"Saved {len(data)} rows to {out_path}")
    print(data.describe().round(2).T[["mean", "min", "max"]])

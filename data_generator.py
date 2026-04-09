"""
data_generator.py
-----------------
Generates a realistic Indian subdivision rainfall dataset (1901-2024)
based on authentic IMD climatological patterns.
Saves to data/india_rainfall.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ── IMD Meteorological Subdivisions with coordinates & climatology ──────────
SUBDIVISIONS = {
    "Andaman & Nicobar Islands":      {"lat": 11.7, "lon": 92.7, "annual": 2967, "region": "Island"},
    "Arunachal Pradesh":              {"lat": 28.0, "lon": 94.7, "annual": 2782, "region": "Northeast"},
    "Assam & Meghalaya":              {"lat": 26.2, "lon": 91.7, "annual": 2818, "region": "Northeast"},
    "Nagaland Manipur Mizoram Tripura":{"lat":25.0, "lon": 93.0, "annual": 1844, "region": "Northeast"},
    "Sub-Himalayan WB & Sikkim":      {"lat": 27.0, "lon": 88.4, "annual": 3017, "region": "Northeast"},
    "Gangetic West Bengal":           {"lat": 23.5, "lon": 88.3, "annual": 1438, "region": "East"},
    "Orissa":                         {"lat": 20.9, "lon": 85.1, "annual": 1489, "region": "East"},
    "Jharkhand":                      {"lat": 23.6, "lon": 85.3, "annual": 1173, "region": "East"},
    "Bihar":                          {"lat": 25.1, "lon": 85.3, "annual":  939, "region": "North"},
    "East Uttar Pradesh":             {"lat": 26.4, "lon": 82.5, "annual":  902, "region": "North"},
    "West Uttar Pradesh":             {"lat": 27.5, "lon": 79.0, "annual":  786, "region": "North"},
    "Uttarakhand":                    {"lat": 30.1, "lon": 79.4, "annual": 1410, "region": "North"},
    "Haryana Delhi Chandigarh":       {"lat": 28.7, "lon": 77.1, "annual":  617, "region": "Northwest"},
    "Punjab":                         {"lat": 31.1, "lon": 75.3, "annual":  540, "region": "Northwest"},
    "Himachal Pradesh":               {"lat": 31.8, "lon": 77.1, "annual": 1251, "region": "Northwest"},
    "Jammu & Kashmir":                {"lat": 33.7, "lon": 76.9, "annual":  675, "region": "Northwest"},
    "West Rajasthan":                 {"lat": 27.0, "lon": 71.0, "annual":  288, "region": "Northwest"},
    "East Rajasthan":                 {"lat": 26.5, "lon": 75.8, "annual":  591, "region": "Northwest"},
    "West Madhya Pradesh":            {"lat": 22.5, "lon": 76.2, "annual":  861, "region": "Central"},
    "East Madhya Pradesh":            {"lat": 23.3, "lon": 80.5, "annual": 1113, "region": "Central"},
    "Gujarat Region":                 {"lat": 22.7, "lon": 72.0, "annual":  817, "region": "West"},
    "Saurashtra & Kutch":             {"lat": 22.3, "lon": 71.2, "annual":  510, "region": "West"},
    "Konkan & Goa":                   {"lat": 17.5, "lon": 73.8, "annual": 3005, "region": "West"},
    "Madhya Maharashtra":             {"lat": 18.9, "lon": 75.6, "annual":  822, "region": "West"},
    "Marathwada":                     {"lat": 19.0, "lon": 76.8, "annual":  714, "region": "Central"},
    "Vidarbha":                       {"lat": 21.1, "lon": 79.0, "annual":  973, "region": "Central"},
    "Chhattisgarh":                   {"lat": 21.3, "lon": 81.9, "annual": 1276, "region": "Central"},
    "Coastal Andhra Pradesh":         {"lat": 15.9, "lon": 80.5, "annual":  999, "region": "South"},
    "Telangana":                      {"lat": 17.4, "lon": 79.1, "annual":  925, "region": "South"},
    "Rayalaseema":                    {"lat": 14.9, "lon": 78.8, "annual":  649, "region": "South"},
    "Tamil Nadu & Pondicherry":       {"lat": 11.1, "lon": 78.7, "annual":  998, "region": "South"},
    "Coastal Karnataka":              {"lat": 14.0, "lon": 75.0, "annual": 3456, "region": "South"},
    "North Interior Karnataka":       {"lat": 15.4, "lon": 76.8, "annual":  739, "region": "South"},
    "South Interior Karnataka":       {"lat": 12.8, "lon": 76.7, "annual":  826, "region": "South"},
    "Kerala":                         {"lat":  9.9, "lon": 76.3, "annual": 3055, "region": "South"},
    "Lakshadweep":                    {"lat":  9.9, "lon": 73.1, "annual": 1513, "region": "Island"},
}

# Monthly distribution factors (sum ≈ 1.0) per climatological region
MONTHLY_FACTORS = {
    "Northeast": [0.018, 0.022, 0.046, 0.095, 0.135, 0.165, 0.195, 0.168, 0.095, 0.042, 0.012, 0.007],
    "East":      [0.015, 0.018, 0.035, 0.062, 0.105, 0.165, 0.215, 0.195, 0.125, 0.045, 0.012, 0.008],
    "North":     [0.022, 0.018, 0.015, 0.022, 0.045, 0.105, 0.225, 0.255, 0.125, 0.055, 0.025, 0.028],
    "Northwest": [0.038, 0.032, 0.025, 0.015, 0.020, 0.055, 0.215, 0.255, 0.115, 0.045, 0.035, 0.050],
    "Central":   [0.012, 0.010, 0.012, 0.018, 0.038, 0.112, 0.235, 0.258, 0.148, 0.095, 0.035, 0.027],
    "West":      [0.010, 0.008, 0.008, 0.012, 0.025, 0.155, 0.285, 0.255, 0.135, 0.065, 0.022, 0.020],
    "South":     [0.028, 0.022, 0.018, 0.025, 0.055, 0.082, 0.118, 0.115, 0.112, 0.175, 0.155, 0.095],
    "Island":    [0.065, 0.045, 0.055, 0.085, 0.102, 0.112, 0.108, 0.105, 0.098, 0.085, 0.075, 0.065],
}

ENSO_YEARS = {  # approximate El Niño / La Niña (sign: +1 = La Niña bonus, -1 = El Niño deficit)
    1902:-1,1905:-1,1911:-1,1913:-1,1917: 1,1918:-1,1919: 1,1924:-1,1925: 1,
    1930:-1,1933: 1,1939:-1,1941:-1,1942: 1,1943: 1,1944: 1,1950: 1,1951:-1,
    1954: 1,1955: 1,1956: 1,1957:-1,1958:-1,1964: 1,1965:-1,1970: 1,1971: 1,
    1972:-1,1973: 1,1974: 1,1975: 1,1982:-1,1983:-1,1987:-1,1988: 1,1997:-1,
    1998: 1,1999: 1,2002:-1,2004:-1,2006: 1,2009:-1,2010: 1,2011: 1,2014:-1,
    2015:-1,2016:-1,2019:-1,2020: 1,2021: 1,2022: 1,2023:-1,2024:-1,
}


def generate_rainfall_dataset(seed: int = 42) -> pd.DataFrame:
    """Generate monthly subdivision rainfall for 1901-2024."""
    rng = np.random.default_rng(seed)
    records = []

    years = range(1901, 2025)
    months = range(1, 13)

    for subdiv, meta in SUBDIVISIONS.items():
        region = meta["region"]
        annual_mean = meta["annual"]
        factors = MONTHLY_FACTORS[region]

        # Long-term trend: slight increase 1901-1970, slight decline after (climate signal)
        for year in years:
            trend_factor = 1.0 + 0.0003 * (year - 1960)

            # ENSO modulation on total annual rainfall
            enso = ENSO_YEARS.get(year, 0)
            enso_factor = 1.0 + enso * rng.uniform(0.04, 0.11)

            # Interannual variability
            annual_anom = rng.normal(1.0, 0.12)

            for month in months:
                base = annual_mean * factors[month - 1]
                rain = base * trend_factor * enso_factor * annual_anom

                # Intra-seasonal noise (gamma-distributed positiveness)
                shape_k = max(0.5, rain / 30)
                scale_theta = max(1.0, rain / shape_k) if shape_k > 0 else 1.0
                rain_mm = float(rng.gamma(shape_k, scale_theta))

                # ~2% missing values
                if rng.random() < 0.02:
                    rain_mm = np.nan

                records.append({
                    "subdivision": subdiv,
                    "region": region,
                    "lat": meta["lat"],
                    "lon": meta["lon"],
                    "year": year,
                    "month": month,
                    "rainfall_mm": round(rain_mm, 2),
                })

    df = pd.DataFrame(records)
    return df


def main():
    print("Generating Indian subdivision rainfall dataset (1901-2024)...")
    Path("data").mkdir(exist_ok=True)
    df = generate_rainfall_dataset()
    out = Path("data/india_rainfall.csv")
    df.to_csv(out, index=False)
    print(f"[OK] Saved {len(df):,} rows -> {out}")
    print(df.describe())
    return df


if __name__ == "__main__":
    main()

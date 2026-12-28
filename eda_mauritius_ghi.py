import glob
import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Recursively find all CSV files inside the DATA folder
DATA_DIR = "DATA"
csv_files = glob.glob(os.path.join(DATA_DIR, "**", "*.csv"), recursive=True)
print(f"Found {len(csv_files)} CSV files inside '{DATA_DIR}/'.")

if not csv_files:
    raise FileNotFoundError(
        f"No CSV files found in '{DATA_DIR}/'. Make sure eda_mauritius_ghi.py is in the same parent folder as DATA/."
    )

# Load and merge all CSVs
dfs = []
for f in csv_files:
    try:
        temp = pd.read_csv(f)
        filename = os.path.basename(f)
        parts = os.path.normpath(f).split(os.sep)

        # Infer island/site from folder structure or filename if missing
        temp["source_file"] = filename
        if len(parts) >= 4:  
            temp["island_inferred"] = parts[-3]
            temp["site_inferred"] = parts[-2]
        else:  
            fn_upper = filename.upper()
            if "AGALEGA" in fn_upper:
                temp["island_inferred"] = "AGALEGA"
            elif "RODRIGUES" in fn_upper or "PORT MATHURIN" in fn_upper or "GRENADE" in fn_upper:
                temp["island_inferred"] = "RODRIGUES"
            else:
                temp["island_inferred"] = "MAURITIUS"
            # Extract prefix before _lat_
            m = re.match(r"^(?:MAURITIUS_|RODRIGUES_)?(.+?)_lat_", filename, re.IGNORECASE)
            temp["site_inferred"] = m.group(1).replace("-", " ").title() if m else "Unknown"

        dfs.append(temp)
    except Exception as e:
        print(f"Skipped {f}: {e}")

df = pd.concat(dfs, ignore_index=True)

# Inspect & auto-standardize column names
print("\nRaw columns:", df.columns.tolist())
col_map = {}
for c in df.columns:
    cl = c.lower()
    if "time" in cl or "date" in cl:
        col_map[c] = "timestamp"
    elif c not in ("site_inferred", "island_inferred", "source_file") and ("site" in cl or "station" in cl):
        col_map[c] = "site"
    elif "lat" in cl:
        col_map[c] = "lat"
    elif "lon" in cl:
        col_map[c] = "lon"
    elif "ghi" in cl or "irrad" in cl:
        col_map[c] = "ghi"

df = df.rename(columns=col_map)

if "site" not in df.columns:
    df["site"] = df["site_inferred"]
else:
    df["site"] = df["site"].fillna(df["site_inferred"])

df["island"] = df["island_inferred"]
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df["ghi"] = pd.to_numeric(df["ghi"], errors="coerce")
df = df.dropna(subset=["timestamp"]).sort_values(["site", "timestamp"]).reset_index(drop=True)

df["hour"] = df["timestamp"].dt.hour
df["month"] = df["timestamp"].dt.month
df["year"] = df["timestamp"].dt.year

# Print exact EDA stats for the 3-page PDF report
print("\n=== DATASET SUMMARY FOR REPORT ===")
print(f"Total rows: {len(df):,}")
print(f"Unique sites ({df['site'].nunique()}): {sorted(df['site'].dropna().unique().tolist())}")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"Missing GHI values: {df['ghi'].isna().sum():,} ({df['ghi'].isna().mean() * 100:.2f}%)")
print(f"Negative GHI values: {(df['ghi'] < 0).sum():,}")
print(f"Zero GHI values: {(df['ghi'] == 0).sum():,}")
print("\nOverall GHI summary (W/m²):\n", df["ghi"].describe().round(2))

site_stats = df.groupby(["island", "site"]).agg(
    rows=("ghi", "count"),
    start=("timestamp", "min"),
    end=("timestamp", "max"),
    mean_ghi=("ghi", "mean"),
    max_ghi=("ghi", "max"),
    missing_pct=("ghi", lambda x: x.isna().mean() * 100)
).sort_values("mean_ghi", ascending=False)
print("\nPer-site summary:\n", site_stats.round(2))

# Generate 3 report-ready charts (300 DPI)
sns.set_theme(style="whitegrid", palette="colorblind")
plt.rcParams.update({"figure.dpi": 300, "font.size": 9.5})

# Chart 1: Diurnal Solar Irradiance Profile (07:00-18:00)
fig, ax = plt.subplots(figsize=(7, 3.6))
hourly = df.groupby("hour")["ghi"].agg(["mean", "std"]).reset_index()
ax.plot(hourly["hour"], hourly["mean"], marker="o", linewidth=2.2, color="#D97706", label="Mean GHI")
ax.fill_between(
    hourly["hour"],
    (hourly["mean"] - hourly["std"]).clip(lower=0),
    hourly["mean"] + hourly["std"],
    alpha=0.2,
    color="#F59E0B",
    label="±1 Std Dev (Cloud Variability)"
)
ax.set_title("Average Diurnal GHI Profile Across Stations (07:00–18:00)")
ax.set_xlabel("Hour of Day (Local Time)")
ax.set_ylabel("GHI (W/m²)")
ax.set_xticks(hourly["hour"])
ax.legend()
plt.tight_layout()
plt.savefig("chart1_diurnal_profile.png")
plt.close()

# Chart 2: Mean Daytime GHI by Station (Spatial Comparison)
fig, ax = plt.subplots(figsize=(7, 3.8))
order = site_stats.reset_index()["site"].tolist()
sns.barplot(
    data=df, x="ghi", y="site", order=order,
    estimator="mean", errorbar="sd", color="#2563EB", ax=ax
)
ax.set_title("Mean Daytime GHI and Variability Across Stations")
ax.set_xlabel("Mean GHI (W/m²) ± 1 SD")
ax.set_ylabel("Station")
plt.tight_layout()
plt.savefig("chart2_site_comparison.png")
plt.close()

# Chart 3: Monthly Seasonal Distribution
fig, ax = plt.subplots(figsize=(7, 3.5))
sns.boxplot(data=df, x="month", y="ghi", color="#10B981", ax=ax, showfliers=False)
ax.set_title("Seasonal Distribution of Daytime GHI by Month")
ax.set_xlabel("Month (1 = Jan, 12 = Dec)")
ax.set_ylabel("GHI (W/m²)")
plt.tight_layout()
plt.savefig("chart3_seasonal_boxplot.png")
plt.close()

print("\nDone! Charts saved next to this script:")
print("  - chart1_diurnal_profile.png")
print("  - chart2_site_comparison.png")
print("  - chart3_seasonal_boxplot.png")
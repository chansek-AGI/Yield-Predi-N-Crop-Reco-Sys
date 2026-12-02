"""Shared helpers: data loading, plots, optional NASA POWER weather fetch."""
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *


def load_crop_data():
    if CROP_CSV.exists():
        print(f"[data] Using REAL dataset: {CROP_CSV.name}")
        df, source = pd.read_csv(CROP_CSV), "real"
    else:
        print("[data] Real crop dataset not found -> using SYNTHETIC sample data")
        if not CROP_SAMPLE_CSV.exists():
            from generate_sample_data import crop_data
            crop_data().to_csv(CROP_SAMPLE_CSV, index=False)
        df, source = pd.read_csv(CROP_SAMPLE_CSV), "synthetic"
    return df.dropna().drop_duplicates(), source


def load_yield_data():
    if YIELD_CSV.exists():
        print(f"[data] Using REAL dataset: {YIELD_CSV.name}")
        df, source = pd.read_csv(YIELD_CSV), "real"
        df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    else:
        print("[data] Real yield dataset not found -> using SYNTHETIC sample data")
        if not YIELD_SAMPLE_CSV.exists():
            from generate_sample_data import yield_data
            yield_data().to_csv(YIELD_SAMPLE_CSV, index=False)
        df, source = pd.read_csv(YIELD_SAMPLE_CSV), "synthetic"
    return df.dropna().drop_duplicates(), source


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def bar_plot(names, values, title, path, xlabel=""):
    order = sorted(range(len(values)), key=lambda i: values[i])
    plt.figure(figsize=(7, 4))
    plt.barh([names[i] for i in order], [values[i] for i in order], color="#2e7d32")
    plt.title(title); plt.xlabel(xlabel); plt.tight_layout()
    plt.savefig(path, dpi=130); plt.close()


def fetch_nasa_power(lat, lon):
    """Optional: climatological averages for a location from NASA POWER.

    Returns dict(temperature [C], humidity [%], rainfall [mm/month]) or None.
    Needs internet access; any failure returns None so the app keeps working.
    """
    import requests
    url = ("https://power.larc.nasa.gov/api/temporal/climatology/point"
           f"?parameters=T2M,RH2M,PRECTOTCORR&community=AG&longitude={lon}&latitude={lat}&format=JSON")
    try:
        p = requests.get(url, timeout=20).json()["properties"]["parameter"]
        return {"temperature": round(p["T2M"]["ANN"], 1),
                "humidity": round(p["RH2M"]["ANN"], 1),
                "rainfall": round(p["PRECTOTCORR"]["ANN"] * 30, 1)}   # mm/day -> mm/month
    except Exception:
        return None

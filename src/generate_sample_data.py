"""Generate SYNTHETIC demo data so the project runs without internet.

The values are approximate typical ranges per crop and are NOT real
measurements. For the final submission, replace them with the real datasets
listed in README.md (just drop the CSVs into data/).
"""
import numpy as np
import pandas as pd
from config import *

rng = np.random.default_rng(RANDOM_STATE)

# crop: (N, P, K, temp, humidity, ph, rainfall)  -> means (approximate)
CROPS = {
    "rice": (80, 48, 40, 24, 82, 6.4, 236), "maize": (78, 48, 20, 22, 65, 6.2, 85),
    "chickpea": (40, 68, 80, 19, 17, 7.3, 80), "kidneybeans": (21, 68, 20, 20, 22, 5.7, 106),
    "pigeonpeas": (21, 68, 20, 28, 49, 5.8, 150), "mothbeans": (21, 48, 20, 28, 53, 6.8, 51),
    "mungbean": (21, 48, 20, 28, 85, 6.7, 48), "blackgram": (40, 67, 19, 30, 65, 7.1, 68),
    "lentil": (19, 68, 20, 25, 65, 6.9, 46), "pomegranate": (19, 19, 40, 22, 90, 6.4, 108),
    "banana": (100, 82, 50, 27, 80, 6.0, 105), "mango": (20, 27, 30, 31, 50, 5.8, 95),
    "grapes": (23, 133, 200, 24, 82, 6.0, 70), "watermelon": (100, 17, 50, 25, 85, 6.5, 50),
    "muskmelon": (100, 17, 50, 28, 92, 6.4, 25), "apple": (21, 134, 200, 22, 92, 5.9, 113),
    "orange": (20, 16, 10, 23, 92, 7.0, 110), "papaya": (50, 59, 50, 34, 92, 6.7, 143),
    "coconut": (22, 17, 31, 27, 95, 6.0, 175), "cotton": (118, 46, 20, 24, 80, 6.9, 80),
    "jute": (78, 46, 40, 25, 80, 6.7, 175), "coffee": (101, 29, 30, 25, 58, 6.8, 158),
}
STD = (8, 8, 6, 2.0, 5, 0.35, 18)
LIMITS = [(0, 140), (5, 145), (5, 205), (8, 44), (14, 100), (3.5, 9.9), (20, 300)]


def crop_data(n_per=100):
    rows = []
    for crop, mean in CROPS.items():
        x = rng.normal(mean, STD, size=(n_per, 7))
        for j, (lo, hi) in enumerate(LIMITS):
            x[:, j] = np.clip(x[:, j], lo, hi)
        d = pd.DataFrame(x, columns=CROP_FEATURES).round(2)
        d[CROP_TARGET] = crop
        rows.append(d)
    return pd.concat(rows).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)


def yield_data(n=6000):
    areas = ["India", "Brazil", "Kenya", "Pakistan", "Mexico", "Nigeria", "Egypt", "Spain", "Turkey", "Ghana"]
    # base yield (hg/ha), optimum rainfall (mm), optimum temp (C)
    items = {"Maize": (35000, 900, 22), "Rice, paddy": (40000, 1500, 25), "Wheat": (30000, 700, 17),
             "Potatoes": (180000, 800, 17), "Soybeans": (20000, 900, 23), "Sorghum": (15000, 600, 26),
             "Cassava": (100000, 1100, 27), "Sweet potatoes": (120000, 1000, 24)}
    area_f = {a: rng.uniform(0.7, 1.3) for a in areas}
    rows = []
    for _ in range(n):
        a = rng.choice(areas); it = rng.choice(list(items))
        base, r0, t0 = items[it]
        year = int(rng.integers(1990, 2014))
        rain = float(np.clip(rng.normal(r0, 350), 100, 3000))
        temp = float(np.clip(rng.normal(t0, 4), 5, 35))
        pest = float(rng.uniform(10, 40000))
        f_r = np.exp(-((rain - r0) / (0.7 * r0)) ** 2)
        f_t = np.exp(-((temp - t0) / 7) ** 2)
        f_p = 1 + 0.12 * np.log1p(pest) / 10
        f_y = 1 + 0.01 * (year - 1990)
        y = base * area_f[a] * (0.35 + 0.65 * f_r * f_t) * f_p * f_y * rng.normal(1, 0.06)
        rows.append([a, it, year, int(max(y, 1000)), round(rain, 1), round(pest, 1), round(temp, 2)])
    return pd.DataFrame(rows, columns=["Area", "Item", "Year", YIELD_TARGET, YIELD_NUM[1], YIELD_NUM[2], YIELD_NUM[3]])


if __name__ == "__main__":
    crop_data().to_csv(CROP_SAMPLE_CSV, index=False)
    yield_data().to_csv(YIELD_SAMPLE_CSV, index=False)
    print("Synthetic sample data written to", DATA_DIR)

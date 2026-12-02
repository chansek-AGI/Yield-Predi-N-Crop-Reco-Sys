"""Train and compare yield-prediction regressors; save the best pipeline."""
import joblib, numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from config import *
from utils import load_yield_data, save_json, bar_plot


def build_models():
    models = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(max_depth=14, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }
    try:                                   # optional dependency
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6,
                                         random_state=RANDOM_STATE, n_jobs=-1)
    except ImportError:
        pass
    return models


def main():
    df, source = load_yield_data()
    X, y = df[YIELD_CAT + YIELD_NUM], df[YIELD_TARGET] / 10000.0     # target in tonnes/ha
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

    results, fitted = {}, {}
    for name, m in build_models().items():
        prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), YIELD_CAT),
                                  ("num", StandardScaler(), YIELD_NUM)])
        pipe = Pipeline([("prep", prep), ("model", m)])
        cv_r2 = cross_val_score(pipe, Xtr, ytr, cv=KFold(5, shuffle=True, random_state=RANDOM_STATE),
                                scoring="r2").mean()
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        results[name] = {"cv_r2": round(cv_r2, 4), "MAE_t_ha": round(mean_absolute_error(yte, pred), 4),
                         "RMSE_t_ha": round(float(np.sqrt(mean_squared_error(yte, pred))), 4),
                         "R2": round(r2_score(yte, pred), 4)}
        fitted[name] = pipe
        print(f"{name:20s} CV R2={cv_r2:.3f}  Test R2={results[name]['R2']:.3f}  MAE={results[name]['MAE_t_ha']:.3f} t/ha")

    best = max(results, key=lambda k: results[k]["cv_r2"])
    print("\nBest model:", best)
    pipe = fitted[best]
    joblib.dump(pipe, MODEL_DIR / "yield_model.joblib")
    # which crops were seen in which areas, so the app can offer valid choices
    meta = {"areas": sorted(df["Area"].unique().tolist()), "items": sorted(df["Item"].unique().tolist()),
            "year_min": int(df["Year"].min()), "year_max": int(df["Year"].max()),
            "rain_range": [float(df[YIELD_NUM[1]].min()), float(df[YIELD_NUM[1]].max())],
            "pest_range": [float(df[YIELD_NUM[2]].min()), float(df[YIELD_NUM[2]].max())],
            "temp_range": [float(df[YIELD_NUM[3]].min()), float(df[YIELD_NUM[3]].max())]}
    save_json(meta, MODEL_DIR / "yield_meta.json")

    bar_plot(list(results), [v["R2"] for v in results.values()], "Yield prediction - test R2",
             REPORT_DIR / "yield_model_comparison.png", "R2")
    pred = pipe.predict(Xte)
    plt.figure(figsize=(5.5, 5.5))
    plt.scatter(yte, pred, s=6, alpha=.4, color="#2e7d32")
    lim = [0, max(yte.max(), pred.max())]
    plt.plot(lim, lim, "k--", lw=1); plt.xlabel("Actual (t/ha)"); plt.ylabel("Predicted (t/ha)")
    plt.title(f"Actual vs predicted - {best}"); plt.tight_layout()
    plt.savefig(REPORT_DIR / "yield_actual_vs_pred.png", dpi=130); plt.close()

    save_json({"data_source": source, "rows": len(df), "best_model": best, "results": results},
              REPORT_DIR / "yield_metrics.json")


if __name__ == "__main__":
    main()

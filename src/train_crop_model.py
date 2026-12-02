"""Train and compare crop-recommendation classifiers; save the best pipeline."""
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, ConfusionMatrixDisplay)
from config import *
from utils import load_crop_data, save_json, bar_plot


def main():
    df, source = load_crop_data()
    X, y = df[CROP_FEATURES], df[CROP_TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(),
        "SVM (RBF)": SVC(probability=True, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    results, fitted = {}, {}
    for name, m in models.items():
        pipe = Pipeline([("scale", StandardScaler()), ("model", m)])
        cv_acc = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="accuracy").mean()
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        p, r, f, _ = precision_recall_fscore_support(yte, pred, average="weighted", zero_division=0)
        results[name] = {"cv_accuracy": round(cv_acc, 4), "test_accuracy": round(accuracy_score(yte, pred), 4),
                         "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}
        fitted[name] = pipe
        print(f"{name:20s} CV={cv_acc:.3f}  Test={results[name]['test_accuracy']:.3f}  F1={f:.3f}")

    best = max(results, key=lambda k: results[k]["cv_accuracy"])
    print("\nBest model:", best)
    pipe = fitted[best]
    joblib.dump(pipe, MODEL_DIR / "crop_model.joblib")

    bar_plot(list(results), [v["test_accuracy"] for v in results.values()],
             "Crop recommendation - test accuracy", REPORT_DIR / "crop_model_comparison.png", "Accuracy")
    fig, ax = plt.subplots(figsize=(11, 10))
    ConfusionMatrixDisplay(confusion_matrix(yte, pipe.predict(Xte), labels=pipe.classes_),
                           display_labels=pipe.classes_).plot(ax=ax, xticks_rotation=90, colorbar=False, cmap="Greens")
    plt.title(f"Confusion matrix - {best}"); plt.tight_layout()
    plt.savefig(REPORT_DIR / "crop_confusion_matrix.png", dpi=110); plt.close()

    rf = fitted["Random Forest"].named_steps["model"]
    bar_plot(CROP_FEATURES, list(rf.feature_importances_), "Feature importance (Random Forest)",
             REPORT_DIR / "crop_feature_importance.png", "Importance")

    ranges = df.groupby(CROP_TARGET)[CROP_FEATURES].agg(["min", "mean", "max"]).round(1)
    ranges.columns = ["_".join(c) for c in ranges.columns]
    ranges.to_csv(MODEL_DIR / "crop_ranges.csv")

    save_json({"data_source": source, "rows": len(df), "best_model": best, "results": results,
               "feature_importance": dict(zip(CROP_FEATURES, map(float, rf.feature_importances_)))},
              REPORT_DIR / "crop_metrics.json")


if __name__ == "__main__":
    main()

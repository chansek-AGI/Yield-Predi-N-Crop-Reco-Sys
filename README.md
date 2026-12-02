# Yield Prediction and Crop Recommendation System Using Weather and Soil Data

Two machine-learning modules and a web app:

| Module | Task | Input | Output |
|---|---|---|---|
| Crop recommendation | Classification (22 crops) | N, P, K, pH, temperature, humidity, rainfall | Top-3 crops + confidence |
| Yield prediction | Regression | Area, crop, year, rainfall, pesticides, temperature | Yield in tonnes/hectare |

## Folder structure
```
crop_project/
├── app.py                      # Streamlit web app
├── run_all.py                  # trains both models + creates reports
├── requirements.txt
├── data/                       # put real CSVs here (see below)
├── models/                     # saved models (created by run_all.py)
├── reports/                    # metrics JSON + charts (created by run_all.py)
└── src/
    ├── config.py               # paths, feature names
    ├── generate_sample_data.py # SYNTHETIC demo data (offline fallback)
    ├── utils.py                # data loading, plots, NASA POWER fetch
    ├── train_crop_model.py     # 6 classifiers, 5-fold CV, confusion matrix, feature importance
    └── train_yield_model.py    # Ridge, Tree, RF, Gradient Boosting (+XGBoost if installed)
```

## Quick start
```bash
pip install -r requirements.txt
python run_all.py          # trains models, writes models/ and reports/
streamlit run app.py       # opens the web app
```

## Use the REAL datasets (important for submission)
Without them the project trains on **synthetic demo data**, whose scores are not meaningful.

1. **Crop recommendation** – Kaggle "Crop Recommendation Dataset" (atharvaingle).
   Save as `data/Crop_recommendation.csv` (columns: N, P, K, temperature, humidity, ph, rainfall, label).
   https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
2. **Yield prediction** – Kaggle "Crop Yield Prediction Dataset" (patelris), file `yield_df.csv`
   (columns: Area, Item, Year, hg/ha_yield, average_rain_fall_mm_per_year, pesticides_tonnes, avg_temp).
   Save as `data/yield_df.csv`.
   https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset
3. Run `python run_all.py` again; the console prints `Using REAL dataset`.

### Extra sources to improve the project
FAOSTAT (fao.org/faostat) · ICRISAT district data (data.icrisat.org/dld) · data.gov.in ·
Soil Health Card (soilhealth.dac.gov.in) · NASA POWER (power.larc.nasa.gov) · IMD (imdpune.gov.in) ·
SoilGrids (soilgrids.org) · ERA5 (cds.climate.copernicus.eu).
To use India district data, merge on district + year, then add soil columns (N, P, K, pH) as extra
features in `YIELD_NUM` in `src/config.py`.

## Method summary
1. Clean data (drop NA/duplicates) → 2. split 80/20 (stratified for classification) →
3. scale numeric features, one-hot encode Area/Crop → 4. compare models with 5-fold CV →
5. pick best by CV score → 6. evaluate on held-out test set (Accuracy, Precision, Recall, F1 / MAE, RMSE, R²) →
7. save pipeline + charts → 8. serve through Streamlit.

## Team (Group 20)
| Member | Role | Main files |
|---|---|---|
| Chnadrasekhar Sahu | Project lead, data engineering | `src/utils.py`, `src/generate_sample_data.py`, data cleaning |
| Vaibhav Dwivedi | Crop recommendation model | `src/train_crop_model.py` |
| Niraj Puran Rao, Manoj Mus… | Yield prediction model | `src/train_yield_model.py` |
| Kavali Naresh Kumar, Abhis… | Web app and documentation | `app.py`, README, final report |

## Limitations / future work
- The yield dataset has no soil columns; add Soil Health Card / SoilGrids data to include them.
- Rainfall units differ between the two datasets (mm/month vs mm/year); keep them in separate modules.
- Future: real-time weather API for yield, regional languages, fertiliser recommendation, mobile app.

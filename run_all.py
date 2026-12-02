"""One command to run the full pipeline:  python run_all.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
import train_crop_model, train_yield_model

print("=== Crop recommendation ===");  train_crop_model.main()
print("\n=== Yield prediction ===");   train_yield_model.main()
print("\nDone. Launch the app with:  streamlit run app.py")

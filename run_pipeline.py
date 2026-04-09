"""
run_pipeline.py
---------------
Master script: generates data, engineers features, trains models.
Run once before launching the Streamlit app.
"""
import subprocess, sys

PYTHON = sys.executable

steps = [
    ("1/3  Generating dataset...",     ["data_generator.py"]),
    ("2/3  Engineering features...",   ["feature_engineering.py"]),
    ("3/3  Training models...",        ["train_models.py"]),
]

for label, script in steps:
    print(f"\n{'='*60}\n  {label}\n{'='*60}")
    result = subprocess.run([PYTHON] + script, check=True)

print("\n[DONE] Pipeline complete. Run:  streamlit run app.py")

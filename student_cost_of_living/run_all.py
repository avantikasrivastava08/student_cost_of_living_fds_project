"""
Run the complete CampusPulse pipeline in order.

    python run_all.py

Step 1 (data_cleaning_simple.py) runs only if cleaned_dataset.csv is missing and the raw CSV is present.
Then: step2 -> step3 -> step4 -> step5 -> step6. Finally start the dashboard with:
    streamlit run app.py
"""
import subprocess
import sys
import time

from common import CLEANED_FILE, FOLDER

STEPS = [
    "step2_feature_engineering.py",
    "step3_eda.py",
    "step4_statistical_analysis.py",
    "step5_machine_learning.py",
    "step6_insights.py",
]


def run(script):
    print(f"\n{'=' * 70}\n>>> {script}\n{'=' * 70}", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, str(FOLDER / script)], cwd=FOLDER)
    if r.returncode != 0:
        sys.exit(f"\n{script} failed (exit code {r.returncode}). Fix the error above and rerun.")
    print(f"[{script} finished in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    if not CLEANED_FILE.exists():
        run("data_cleaning_simple.py")
    for s in STEPS:
        run(s)
    print("\nAll steps completed. Start the dashboard with:  streamlit run app.py")
